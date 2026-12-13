"""Cube store: per-trade MTM cubes [paths x dates] in float32, chunked by paths, in Zarr.

A 10k x ~290 float32 cube is ~11.6 MB; a 500-trade book is several GB, which is why cubes live on
disk and are memory-mapped on read. An in-process dict cache sits in front of Zarr for hot cubes.
The scenario set is stored alongside so incremental (pre-deal) runs reprice only the new trade.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

try:
    import zarr
    HAVE_ZARR = True
except ImportError:  # pragma: no cover
    HAVE_ZARR = False


class CubeStore:
    def __init__(self, root: str | Path | None, run_id: str, chunk_paths: int = 2000):
        self.run_id = run_id
        self.chunk_paths = chunk_paths
        self._cache: dict[str, np.ndarray] = {}
        self.group = None
        if root is not None and HAVE_ZARR:
            path = Path(root) / run_id / "cubes.zarr"
            if path.exists():
                shutil.rmtree(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.group = zarr.open_group(str(path), mode="w")
            self.path = path

    def put(self, key: str, cube: np.ndarray, persist: bool = True) -> None:
        cube = np.ascontiguousarray(cube, dtype=np.float32)
        self._cache[key] = cube
        if persist and self.group is not None:
            if key in self.group:
                del self.group[key]
            arr = self.group.create_array(key, shape=cube.shape, dtype="float32",
                                          chunks=(min(self.chunk_paths, cube.shape[0]), cube.shape[1]))
            arr[:] = cube

    def get(self, key: str) -> np.ndarray:
        if key in self._cache:
            return self._cache[key]
        if self.group is not None and key in self.group:
            arr = self.group[key][:]
            self._cache[key] = arr
            return arr
        raise KeyError(key)

    def delete(self, key: str) -> None:
        self._cache.pop(key, None)
        if self.group is not None and key in self.group:
            del self.group[key]

    def keys(self) -> list[str]:
        return list(self._cache)

    def nbytes(self) -> int:
        return int(sum(v.nbytes for v in self._cache.values()))

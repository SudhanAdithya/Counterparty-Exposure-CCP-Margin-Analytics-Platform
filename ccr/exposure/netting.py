"""Netting: the netting-set value cube is the sum of its trade cubes (accumulated in float64)."""
from __future__ import annotations

import numpy as np


def net(cubes: list[np.ndarray] | dict) -> np.ndarray:
    items = list(cubes.values()) if isinstance(cubes, dict) else list(cubes)
    if not items:
        raise ValueError("empty netting set")
    total = np.zeros(items[0].shape, dtype=np.float64)
    for c in items:
        total += c
    return total

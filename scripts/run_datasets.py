"""Run the full platform across market regimes x trade books and write reports/dataset_results.{json,md}.

Datasets
  markets : 2021-06-25 (low rates), 2023-07-07 (inverted, high vol), 2026-12-11 (latest FRED)
  books   : mixed60 (seed 11), large200 (seed 22, 200 trades), directional40 (seed 23, one-way books)
Also writes the SA-CCR vs simulation comparison across CSA settings (docs deliverable) and charts.

    python scripts/run_datasets.py [--paths 10000]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _style import BLUE, CRITICAL, ORANGE, SERIES, TEXT2, mm, setup  # noqa: E402

from ccr.domain.models import CSA, IRSwap  # noqa: E402
from ccr.engine.book import DIRECTIONAL_PROFILE, LIMITS, generate_book  # noqa: E402
from ccr.engine.run import Engine  # noqa: E402
from ccr.exposure.collateral import apply_csa  # noqa: E402
from ccr.exposure.metrics import compute_metrics  # noqa: E402
from ccr.marketdata.market import SNAPSHOTS, build_market  # noqa: E402
from ccr.regulatory.sa_ccr import sa_ccr_for_netting_set  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
BOOKS = [("mixed60", 60, 11, None), ("large200", 200, 22, None), ("directional40", 40, 23, DIRECTIONAL_PROFILE)]
CSA_SETTINGS = {
    "No CSA": None,
    "Zero threshold (MPoR 10d)": CSA(threshold_cpty=0, threshold_bank=0, mta=0.5e6, mpor_days=10),
    "Zero threshold (MPoR 20d)": CSA(threshold_cpty=0, threshold_bank=0, mta=0.5e6, mpor_days=20),
    "Large threshold (25mm)": CSA(threshold_cpty=25e6, threshold_bank=25e6, mta=1e6, mpor_days=10),
}


def csa_comparison(eng: Engine, ns_id: str) -> list[dict]:
    s = eng.states[ns_id]
    trades = [eng.trades[t] for t in s.trade_ids]
    rows = []
    for name, csa in CSA_SETTINGS.items():
        coll = apply_csa(s.V_all, eng.grid, csa)
        res = compute_metrics(ns_id, eng.grid.exposure_times, coll.E, s.maturity)
        sa = sa_ccr_for_netting_set(trades, csa, eng.market)
        rows.append({"csa": name, "imm_eepe": res.eepe, "imm_ead": res.ead, "peak_pfe99": res.peak_pfe99,
                     "sa_ccr_ead": sa["EAD"], "sa_rc": sa["RC"], "sa_addon": sa["addon"],
                     "sa_multiplier": sa["multiplier"], "sa_pfe": sa["PFE"], "cap_applied": sa.get("cap_applied", False),
                     "ratio": sa["EAD"] / res.ead if res.ead > 0 else None,
                     "_ee": res.ee, "_pfe": res.pfe99})
    return rows


def run(paths: int) -> dict:
    out = {"paths": paths, "datasets": [], "csa_comparison": {}}
    tmp = Path(tempfile.mkdtemp(prefix="ccr-runs-"))
    for asof in SNAPSHOTS:
        mkt = build_market(asof)
        for name, n, seed, profile in BOOKS:
            book = generate_book(mkt, n, seed, profile=profile)
            t0 = time.perf_counter()
            eng = Engine(book, mkt, n_paths=paths, seed=20261213, runs_dir=tmp if name == "large200" else None,
                         limits_table=LIMITS, persist_cubes=(name == "large200")).run()
            run_s = time.perf_counter() - t0
            a = mkt.asof
            probe = IRSwap(trade_id="PROBE", netting_set_id="NS_A1", notional=50e6, start=a,
                           maturity=a.replace(year=a.year + 10), fixed_rate=round(mkt.quotes["DGS10"], 5), pay_fixed=True)
            lat = [eng.whatif_trade("NS_A1", probe)["elapsed_ms"] for _ in range(3)]
            ns_rows = {}
            for ns_id, s in eng.states.items():
                r = s.result
                cmp_ = eng.compare_sa_ccr(ns_id)
                ns_rows[ns_id] = {"n_trades": len(s.trade_ids), "csa": s.ns.csa.model_dump() if s.ns.csa else None,
                                  "mtm": r.mtm, "epe": r.epe, "eepe": r.eepe, "ead": r.ead, "peak_pfe99": r.peak_pfe99,
                                  "sa_ccr_ead": cmp_["sa_ccr_ead"], "ratio": cmp_["ratio_sa_ccr_to_imm"]}
            limits = {c.counterparty_id: eng.check_limits(c.counterparty_id)["n_breaches"] for c in book.counterparties}
            ccp = {}
            for cp in sorted(eng.members()):
                cm = eng.ccp_model(cp)
                cur = cm.current_im()
                bt = {m: cm.backtest(m) for m in ("HS", "FHS", "APC")}
                ccp[cp] = {"HS": cur["HS_VaR99"], "FHS": cur["FHS_VaR99"], "APC": cur["APC_IM"], "ES": cur["HS_ES99"],
                           "backtest": {m: {k: b[k] for k in ("n_obs", "n_breaches", "expected_breaches",
                                                              "kupiec_pvalue", "christoffersen_pvalue", "traffic_light",
                                                              "max_shortfall", "im_peak_to_trough")}
                                        for m, b in bt.items()}}
                if asof == "2026-12-11" and name == "mixed60":
                    ser = bt["HS"]["series"]
                    out.setdefault("_series", {})[cp] = ser
            stress = eng.ccp_stress()
            rec = {"asof": asof, "regime": SNAPSHOTS[asof], "book": name, "n_trades": len(book.trades),
                   "run_id": eng.run_id, "run_seconds": run_s, "timings": eng.timer.t,
                   "whatif_ms_min": min(lat), "market": {"hw_sigma": mkt.hw.sigma, "normal_vol": mkt.normal_vol,
                                                         "fx_vol": mkt.fx_vol, "rho": mkt.rho, "fx_spot": mkt.fx_spot,
                                                         "quotes": mkt.quotes},
                   "netting_sets": ns_rows, "limit_breaches": limits, "ccp": ccp,
                   "cover_1": stress["cover_1"], "cover_2": stress["cover_2"]}
            out["datasets"].append(rec)
            if name == "mixed60":
                out["csa_comparison"][asof] = {"balanced (NS_A1 trades)": csa_comparison(eng, "NS_A1"),
                                               "directional (NS_B trades)": csa_comparison(eng, "NS_B")}
                if asof == "2026-12-11":
                    out["_grid_times"] = eng.grid.exposure_times
            print(f"{asof} {name:14s} trades={len(book.trades):3d} run={run_s:5.1f}s whatif={min(lat):5.0f}ms "
                  f"run_id={eng.run_id}", flush=True)
            del eng
    return out


def fmt_mm(v):
    return f"{v / 1e6:,.2f}"


def write_markdown(res: dict) -> str:
    L = ["# Multi-dataset results", "",
         f"All runs: {res['paths']:,} paths, seed 20261213, exact Hull-White/FX simulation, weekly->quarterly grid to 31y. "
         "Amounts in USD millions. Generated by `scripts/run_datasets.py`.", ""]
    L += ["## Market regimes (calibrated from FRED)", "",
          "| As-of | Regime | 2Y | 10Y | 30Y | HW sigma | 10Y normal vol | EURUSD | FX vol | rho(rates,FX) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for d in res["datasets"]:
        if d["asof"] in seen:
            continue
        seen.add(d["asof"])
        m = d["market"]; q = m["quotes"]
        L.append(f"| {d['asof']} | {d['regime']} | {q['DGS2']*100:.2f}% | {q['DGS10']*100:.2f}% | {q['DGS30']*100:.2f}% | "
                 f"{m['hw_sigma']*1e4:.0f}bp | {m['normal_vol']*1e4:.0f}bp | {m['fx_spot']:.4f} | {m['fx_vol']*100:.1f}% | {m['rho']:+.2f} |")
    L += ["", "## Run summary", "", "| As-of | Book | Trades | Run time (s) | Pricing (s) | Pre-deal what-if (ms) | Run id | Limit breaches | Cover-2 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d in res["datasets"]:
        nb = sum(d["limit_breaches"].values())
        L.append(f"| {d['asof']} | {d['book']} | {d['n_trades']} | {d['run_seconds']:.1f} | {d['timings']['pricing']:.1f} | "
                 f"{d['whatif_ms_min']:.0f} | `{d['run_id']}` | {nb} | {fmt_mm(d['cover_2'])} |")
    L += ["", "## Exposure by netting set (EAD = 1.4 x Effective EPE) vs SA-CCR", ""]
    for d in res["datasets"]:
        L += [f"### {d['asof']} / {d['book']}", "", "| Netting set | CSA | Trades | MTM | EPE | EEPE | EAD (model) | Peak PFE99 | SA-CCR EAD | SA-CCR / model |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ns, r in d["netting_sets"].items():
            c = r["csa"]
            csa = "none" if not c else f"TH {c['threshold_cpty']/1e6:.0f}mm, IA {c['independent_amount']/1e6:.0f}mm, MPoR {c['mpor_days']}d"
            ratio = f"{r['ratio']:.2f}x" if r["ratio"] else "n/a (model EAD 0)"
            L.append(f"| {ns} | {csa} | {r['n_trades']} | {fmt_mm(r['mtm'])} | {fmt_mm(r['epe'])} | {fmt_mm(r['eepe'])} | "
                     f"{fmt_mm(r['ead'])} | {fmt_mm(r['peak_pfe99'])} | {fmt_mm(r['sa_ccr_ead'])} | {ratio} |")
        L.append("")
    L += ["## CCP initial margin and adequacy backtest (99%, 1-week MPoR, weekly 2021-2026)", ""]
    for d in res["datasets"]:
        if d["book"] != "mixed60":
            continue
        L += [f"### {d['asof']} / mixed60", "", "| Member | HS IM | FHS IM | APC IM | HS ES | HS breaches (exp.) | HS Kupiec p | HS zone | FHS breaches | FHS zone | APC breaches | APC zone |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cp, c in d["ccp"].items():
            b = c["backtest"]
            L.append(f"| {cp} | {fmt_mm(c['HS'])} | {fmt_mm(c['FHS'])} | {fmt_mm(c['APC'])} | {fmt_mm(c['ES'])} | "
                     f"{b['HS']['n_breaches']} / {b['HS']['n_obs']} ({b['HS']['expected_breaches']:.1f}) | {b['HS']['kupiec_pvalue']:.2f} | "
                     f"{b['HS']['traffic_light']} | {b['FHS']['n_breaches']} | {b['FHS']['traffic_light']} | "
                     f"{b['APC']['n_breaches']} | {b['APC']['traffic_light']} |")
        L.append(f"\nCover-1 {fmt_mm(d['cover_1'])}mm, Cover-2 {fmt_mm(d['cover_2'])}mm (uncovered stress loss beyond APC IM).\n")
    return "\n".join(L)


def write_csa_table(res: dict) -> str:
    L = ["| As-of | Portfolio | CSA setting | Model EEPE | Model EAD | Peak PFE99 | SA-CCR RC | SA-CCR add-on | Multiplier | SA-CCR EAD | SA-CCR / model |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for asof, ports in res["csa_comparison"].items():
        for pname, rows in ports.items():
            for r in rows:
                ratio = f"{r['ratio']:.2f}x" if r["ratio"] else "n/a"
                cap = " (capped)" if r["cap_applied"] else ""
                L.append(f"| {asof} | {pname} | {r['csa']} | {fmt_mm(r['imm_eepe'])} | {fmt_mm(r['imm_ead'])} | {fmt_mm(r['peak_pfe99'])} | "
                         f"{fmt_mm(r['sa_rc'])} | {fmt_mm(r['sa_addon'])} | {r['sa_multiplier']:.3f} | {fmt_mm(r['sa_ccr_ead'])}{cap} | {ratio} |")
    return "\n".join(L)


def charts(res: dict) -> None:
    import matplotlib.pyplot as plt
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    t = res["_grid_times"]
    rows = res["csa_comparison"]["2026-12-11"]["directional (NS_B trades)"]
    pick = [rows[0], rows[3], rows[1]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for r, c in zip(pick, SERIES):
        ax.plot(t, r["_pfe"], color=c, label=f"{r['csa']}: peak \\${r['peak_pfe99']/1e6:,.0f}mm, EAD \\${r['imm_ead']/1e6:,.1f}mm")
    last = t[np.flatnonzero(pick[0]["_pfe"] > 0)[-1]] if np.any(pick[0]["_pfe"] > 0) else t[-1]
    ax.set_xlim(0, float(np.ceil(last + 1))); ax.set_xlabel("Years"); mm(ax)
    ax.set_title("99% PFE of the same directional portfolio under three CSA settings (2026-12-11)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "pfe_by_csa.png"); plt.close(fig)

    # SA-CCR vs model EAD by CSA setting, small multiples by portfolio
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, (pname, rows) in zip(axes, res["csa_comparison"]["2026-12-11"].items()):
        x = np.arange(len(rows)); w = 0.38
        imm = [r["imm_ead"] for r in rows]; sa = [r["sa_ccr_ead"] for r in rows]
        ax.bar(x - w / 2 - 0.01, imm, w, color=BLUE, label="Model EAD (1.4 x EEPE)")
        ax.bar(x + w / 2 + 0.01, sa, w, color=ORANGE, label="SA-CCR EAD")
        for xi, v in zip(x - w / 2, imm):
            ax.annotate(f"{v/1e6:,.1f}", (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
        for xi, v in zip(x + w / 2, sa):
            ax.annotate(f"{v/1e6:,.1f}", (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
        ax.set_xticks(x, [r["csa"].replace(" (", "\n(") for r in rows], fontsize=8)
        ax.set_title(pname); mm(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("Model vs SA-CCR EAD across CSA settings, USD mm (2026-12-11)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(FIG / "saccr_vs_model.png"); plt.close(fig)

    # CCP backtest for the largest member
    if res.get("_series"):
        cp = "CPTY_B" if "CPTY_B" in res["_series"] else next(iter(res["_series"]))
        ser = res["_series"][cp]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(ser.index, ser["loss"].clip(lower=0), width=5, color="#b9b9b9", label="Realised weekly loss")
        ax.plot(ser.index, ser["im"], color=BLUE, label="HS IM (99%, 1w, 3y lookback)")
        b = ser[ser["breach"]]
        ax.scatter(b.index, b["loss"], s=36, color=CRITICAL, zorder=3, label=f"Breach ({len(b)})")
        for d, r in b.iterrows():
            ax.annotate(f"breach {d.date()}", (d, r["loss"]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=TEXT2)
        mm(ax); ax.set_title(f"CCP IM adequacy backtest, {cp} portfolio (realised losses vs IM, 2021-2026)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "ccp_backtest.png"); plt.close(fig)


def charts_only(paths: int) -> None:
    mkt = build_market("2026-12-11")
    eng = Engine(generate_book(mkt, 60, 11), mkt, n_paths=paths, seed=20261213, runs_dir=None, limits_table=LIMITS,
                 persist_cubes=False).run()
    res = {"_grid_times": eng.grid.exposure_times,
           "csa_comparison": {"2026-12-11": {"balanced (NS_A1 trades)": csa_comparison(eng, "NS_A1"),
                                             "directional (NS_B trades)": csa_comparison(eng, "NS_B")}},
           "_series": {"CPTY_B": eng.ccp_model("CPTY_B").backtest("HS")["series"]}}
    charts(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=10_000)
    ap.add_argument("--charts-only", action="store_true")
    a = ap.parse_args()
    if a.charts_only:
        charts_only(a.paths)
        return
    res = run(a.paths)
    charts(res)
    REPORTS.mkdir(exist_ok=True)
    md = write_markdown(res)
    csa_md = write_csa_table(res)
    (REPORTS / "dataset_results.md").write_text(md + "\n\n## SA-CCR vs model across CSA settings\n\n" + csa_md + "\n")
    (REPORTS / "csa_comparison_table.md").write_text(csa_md + "\n")
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    for asof in clean["csa_comparison"].values():
        for rows in asof.values():
            for r in rows:
                r.pop("_ee", None); r.pop("_pfe", None)
    (REPORTS / "dataset_results.json").write_text(json.dumps(clean, indent=1, default=str))
    print("wrote reports/dataset_results.md")


if __name__ == "__main__":
    main()

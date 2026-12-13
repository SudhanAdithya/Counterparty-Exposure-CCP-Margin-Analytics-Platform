"""Template composer: turns tool outputs into answers. Every number is formatted from a tool output field."""
from __future__ import annotations

from ccr.agent.grounding import fmt_money, fmt_pct, fmt_ratio, fmt_years

REFUSALS = {
    "out_of_scope": ("I can only answer counterparty exposure, SA-CCR, limit and CCP margin questions, and only "
                     "with numbers produced by the exposure engine's tools. This question is outside that scope."),
    "need_counterparty": ("Which counterparty or netting set do you mean? Known counterparties: CPTY_A (Atlas), "
                          "CPTY_B (Borealis), CPTY_C (Cobalt), CPTY_D (Delphi), CPTY_E (Equinox)."),
}


def _profile_line(profile: list[dict], key: str) -> str:
    pts = [p for p in profile if p["tenor_years"] in (1.0, 2.0, 5.0, 10.0)]
    return ", ".join(f"{p['tenor_years']:.0f}y {fmt_money(p[key])}" for p in pts)


def _ns_block(e: dict) -> str:
    csa = e.get("csa")
    csa_txt = ("no CSA" if not csa else
               f"CSA threshold {fmt_money(csa['threshold_cpty'])}, MTA {fmt_money(csa['mta'])}, "
               f"IA {fmt_money(csa['independent_amount'])}, MPoR {csa['mpor_days']} days")
    metric = e.get("metric", "pfe99")
    label = {"pfe99": "99% PFE", "pfe95": "95% PFE", "ee": "EE", "eee": "Effective EE"}[metric]
    s = (f"{e['netting_set_id']} ({csa_txt}, {e['n_trades']} trades): MTM {fmt_money(e['mtm'])}, "
         f"EPE {fmt_money(e['epe'])}, Effective EPE {fmt_money(e['eepe'])}, EAD {fmt_money(e['ead'])} "
         f"(alpha 1.4 x EEPE). Peak 99% PFE {fmt_money(e['peak_pfe99'])} at {fmt_years(e['peak_pfe99_time'])}.")
    line = _profile_line(e["profile"], metric)
    if line:
        s += f" {label} profile: {line}."
    return s


def get_exposure(r: dict, args: dict) -> str:
    if "netting_sets" in r:
        body = "\n".join("- " + _ns_block(e) for e in r["netting_sets"])
        return f"{r['counterparty_id']} exposure (total EAD {fmt_money(r['total_ead'])}):\n{body}\n[run_id {r['run_id']}]"
    return f"{_ns_block(r)}\n[run_id {r['run_id']}]"


def _trade_desc(t: dict) -> str:
    if t.get("trade_type") == "IRSwap":
        return (f"{'payer' if t['pay_fixed'] else 'receiver'} SOFR swap, notional {fmt_money(t['notional'])}, "
                f"fixed {fmt_pct(t['fixed_rate'] * 100, 3)}, maturing {t['maturity']}")
    return (f"{'buy' if t['buy_base'] else 'sell'} EUR forward, EUR notional {fmt_money(t['notional']).replace('$', '')}, "
            f"strike {t['strike']:.4f}, maturing {t['maturity']}")


def add_hypothetical_trade(r: dict, args: dict) -> str:
    b, a, inc = r["before"], r["after"], r["incremental"]
    direction = "rises" if inc["peak_pfe99"] > 0 else "falls"
    s = (f"Adding a {_trade_desc(r['trade'])} to {r['netting_set_id']} (trade MTM {fmt_money(r['trade_mtm'])}): "
         f"peak 99% PFE {direction} from {fmt_money(b['peak_pfe99'])} to {fmt_money(a['peak_pfe99'])} "
         f"({fmt_money(inc['peak_pfe99'])}); Effective EPE {fmt_money(b['eepe'])} -> {fmt_money(a['eepe'])}; "
         f"incremental EAD {fmt_money(inc['ead'])} (EAD {fmt_money(b['ead'])} -> {fmt_money(a['ead'])}). "
         f"Computed incrementally in {r['elapsed_ms']:.0f} ms.")
    return s + f"\n[run_id {r['run_id']}]"


def apply_shock(r: dict, args: dict) -> str:
    sh, b, s_ = r["shock"], r["base"], r["shocked"]
    parts = []
    if sh["rates_bp"]:
        parts.append(f"{sh['rates_bp']:+.0f}bp parallel USD rates")
    if sh["fx_pct"]:
        parts.append(f"EURUSD {sh['fx_pct']:+.1f}%")
    return (f"Under {' and '.join(parts)} for {r['netting_set_id']}: MTM {fmt_money(b['mtm'])} -> {fmt_money(s_['mtm'])}, "
            f"Effective EPE {fmt_money(b['eepe'])} -> {fmt_money(s_['eepe'])}, EAD {fmt_money(b['ead'])} -> "
            f"{fmt_money(s_['ead'])}, peak 99% PFE {fmt_money(b['peak_pfe99'])} -> {fmt_money(s_['peak_pfe99'])}. "
            f"Same random numbers as the base run, so the change isolates the shock.\n[run_id {r['run_id']}]")


def compare_sa_ccr(r: dict, args: dict) -> str:
    sa = r["sa_ccr"]
    ratio = r["ratio_sa_ccr_to_imm"]
    s = (f"{r['netting_set_id']}: model (IMM-style) EAD {fmt_money(r['imm_ead'])} vs SA-CCR EAD {fmt_money(r['sa_ccr_ead'])}"
         + (f" (SA-CCR is {fmt_ratio(ratio)} the model)" if ratio is not None else "") + ". "
         f"SA-CCR components: RC {fmt_money(sa['RC'])}, add-on {fmt_money(sa['addon'])} (IR {fmt_money(r['sa_ccr_addon_ir'])}, "
         f"FX {fmt_money(r['sa_ccr_addon_fx'])}), multiplier {sa['multiplier']:.3f}, PFE {fmt_money(sa['PFE'])}.")
    if r["csa"] is None:
        why = (" Why they differ: without a CSA, SA-CCR uses supervisory add-ons on adjusted notionals with only "
               "partial offsetting across maturity buckets, while the simulation nets trades path by path.")
    elif r["csa"]["threshold_cpty"] > 0:
        why = (" Why they differ: SA-CCR adds the full threshold plus MTA to the replacement cost floor, while the "
               "simulation only feels the threshold on paths where exposure exceeds it.")
    else:
        why = (" Why they differ: with a zero-threshold CSA both measures are driven by the margin period of risk; "
               "SA-CCR's margined maturity factor is a supervisory proxy for the MPoR move the simulation computes.")
    if r.get("cap_applied"):
        why += " The margined SA-CCR EAD was capped at the unmargined EAD."
    return s + why + f"\n[run_id {r['run_id']}]"


def explain_drivers(r: dict, args: dict) -> str:
    lines = []
    for x in r["top"]:
        share = f" ({fmt_pct(x['share_pct'])} of EPE)" if x["share_pct"] is not None else ""
        lines.append(f"- {x['trade_id']}: {x['description']}, EPE contribution {fmt_money(x['contribution_epe'])}{share}")
    s = (f"Top {len(r['top'])} exposure drivers in {r['netting_set_id']} (Euler allocation, EPE {fmt_money(r['epe'])}, "
         f"{r['n_trades']} trades):\n" + "\n".join(lines))
    if abs(r["csa_residual"]) > 1:
        s += f"\nCSA terms (threshold/MTA/IA) account for {fmt_money(r['csa_residual'])} not attributable to single trades."
    return s + f"\n[run_id {r['run_id']}]"


def check_limits(r: dict, args: dict) -> str:
    rows = [f"{b['bucket']}: peak PFE99 {fmt_money(b['peak_pfe99'])} vs limit {fmt_money(b['limit'])} "
            f"({fmt_pct(b['utilisation_pct'])})" for b in r["buckets"] if b["limit"]]
    head = f"{r['counterparty_id']} has {r['n_breaches']} limit breach(es)" + ("" if r["n_breaches"] else ", within all PFE limits")
    return f"{head} (netting sets {', '.join(r['netting_sets'])}). " + "; ".join(rows) + f".\n[run_id {r['run_id']}]"


def get_ccp_margin(r: dict, args: dict) -> str:
    im, bt = r["im"], r["backtest"]
    s = (f"CCP initial margin for {r['counterparty_id']} (99%, {im['horizon']}, {im['lookback_weeks']}-week lookback): "
         f"HS VaR {fmt_money(im['HS_VaR99'])}, filtered HS {fmt_money(im['FHS_VaR99'])}, "
         f"anti-procyclical IM {fmt_money(im['APC_IM'])}, HS ES {fmt_money(im['HS_ES99'])}. "
         f"Backtest of the {bt['model']} model: {bt['n_breaches']} breaches in {bt['n_obs']} weeks "
         f"(expected {bt['expected_breaches']:.1f}), Kupiec p-value {bt['kupiec_pvalue']:.2f}, "
         f"traffic light {bt['traffic_light']}, max shortfall {fmt_money(bt['max_shortfall'])}.")
    worst = sorted(r["breaches"], key=lambda x: -x["shortfall"])[:3]
    if worst:
        s += " Largest breaches: " + "; ".join(
            f"{w['date']} loss {fmt_money(w['loss'])} vs IM {fmt_money(w['im'])} (driver {w['driver']})" for w in worst) + "."
    return s + f"\n[run_id {r['run_id']}]"


def run_ccp_stress(r: dict, args: dict) -> str:
    rows = [f"{m}: worst {v['worst_scenario']} loss {fmt_money(v['worst_loss'])}, IM {fmt_money(v['im'])}, "
            f"uncovered {fmt_money(v['uncovered'])}" for m, v in sorted(r["members"].items())]
    return (f"CCP stress test: Cover-1 {fmt_money(r['cover_1'])}, Cover-2 {fmt_money(r['cover_2'])} "
            f"(uncovered stress losses beyond anti-procyclical IM).\n- " + "\n- ".join(rows) + f"\n[run_id {r['run_id']}]")


COMPOSERS = {"get_exposure": get_exposure, "add_hypothetical_trade": add_hypothetical_trade, "apply_shock": apply_shock,
             "compare_sa_ccr": compare_sa_ccr, "explain_drivers": explain_drivers, "check_limits": check_limits,
             "get_ccp_margin": get_ccp_margin, "run_ccp_stress": run_ccp_stress}


def compose(results: list[tuple[str, dict, dict]]) -> str:
    return "\n\n".join(COMPOSERS[name](out, args) for name, args, out in results)

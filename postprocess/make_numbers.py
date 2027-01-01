"""
Numbers quoted in the manuscript text, as LaTeX macros, with a source map.

  paper/numbers.tex      \\newcommand{\\R...}{value}   (\\input in the preamble; use the macro in the text)
  paper/numbers_map.csv  macro, value, unit, source file, filter/expression

Every number in the text must be one of these macros (or a table/figure value).
Run from the repo root:  python -m postprocess.make_numbers
"""

import csv
import json
import os
from functools import partial

import numpy as np
import pandas as pd

from . import common as C
from .make_figures import SWIM_RUN, swim_runs

WORD = {45: "FortyFive", 90: "Ninety", 180: "OneEighty"}
SCW = {"S1_Baseline": "SOne", "S2_Contention": "STwo", "S3_PeakStress": "SThree"}
MW = {"LLF": "LLF", "EDF": "EDF", "MPC-only": "MPC", "Offline-Optimal": "Offline", "AQPS-static": "Static",
      "AQPS-RT": "RT", "AQPS-RT-ET": "RTET"}
REG = []


def _put(source, name, value, decimals, unit, expr):
    """Register one macro. Text values (dates, versions) are written as they are."""
    assert name.isalpha(), name   # LaTeX macro names take letters only
    text = value if isinstance(value, str) else f"{value:,.{decimals}f}".replace(",", "{,}")
    REG.append({"macro": "\\R" + name, "value": text, "unit": unit, "source": source, "expression": expr})


def from_file(source):
    """put() for numbers computed from one source file."""
    return partial(_put, source)


def from_runs(exp):
    """The runs of an experiment and put() for numbers computed from them."""
    return C.runs(exp), from_file(f"results/{exp}/summary/runs.csv")


def saving_pct(d, **where):
    """Unit-cost saving of AQPS-RT-ET relative to LLF."""
    cost = {m: C.one(d, method=m, **where).unit_cost_per_kwh for m in ("AQPS-RT-ET", "LLF")}
    return 100 * (1 - cost["AQPS-RT-ET"] / cost["LLF"])


def e1():
    d, put = from_runs("E1")
    for n in (45, 90):
        for s in C.SCEN:
            for m in C.TAB_METHODS:
                r = C.one(d, fleet_size=n, scenario=s, method=m)
                key = f"{MW[m]}{SCW[s]}{WORD[n]}"
                flt = f"fleet_size={n}, scenario={s}, method={m}"
                put("Mission" + key, r.mission_sufficiency_pct, 1, "%", f"mission_sufficiency_pct [{flt}]")
                put("NonPri" + key, r.nonpriority_fulfil_pct, 1, "%", f"nonpriority_fulfil_pct [{flt}]")
                put("UnitCost" + key, r.unit_cost_per_kwh, 3, "$/kWh", f"unit_cost_per_kwh [{flt}]")
                put("NonPriTwoTwo" + key, r.nonpriority_fulfil_22h_pct, 1, "%",
                    f"nonpriority_fulfil_22h_pct [{flt}]")
    gaps = []
    for n in (45, 90):
        offline, online = (C.one(d, fleet_size=n, scenario="S3_PeakStress", method=m)
                           for m in ("Offline-Optimal", "AQPS-RT-ET"))
        gaps.append(offline.nonpriority_fulfil_pct - online.nonpriority_fulfil_pct)
    put("SThreeOfflineGapMin", min(gaps), 1, "pp",
        "min over fleets of nonpriority_fulfil_pct Offline-Optimal - AQPS-RT-ET [S3_PeakStress]")
    put("SThreeOfflineGapMax", max(gaps), 1, "pp",
        "max over fleets of nonpriority_fulfil_pct Offline-Optimal - AQPS-RT-ET [S3_PeakStress]")
    o = d[d.method == "Offline-Optimal"]
    put("OfflineGapMax", 100 * o.offline_mip_gap_bound.max(), 4, "%",
        "100*max(offline_mip_gap_bound) [method=Offline-Optimal]")
    put("OfflineSolveMaxS", o.wall_s.max(), 0, "s", "max(wall_s) [method=Offline-Optimal]")
    # unit-cost saving of AQPS-RT-ET vs LLF, per scenario (range over fleets)
    for s in C.SCEN:
        sv = [saving_pct(d, fleet_size=n, scenario=s) for n in (45, 90)]
        put(f"UnitSaveMin{SCW[s]}", min(sv), 1, "%", f"min over fleets of 100*(1 - $/kWh RT-ET / LLF) [{s}]")
        put(f"UnitSaveMax{SCW[s]}", max(sv), 1, "%", f"max over fleets of 100*(1 - $/kWh RT-ET / LLF) [{s}]")


def swim():
    put = from_file("results/E1/raw/{AQPS-RT-ET,LLF,EDF}_" + SWIM_RUN + ".json.gz")
    _, P, ids = swim_runs()
    pri, npr = ids[:2], ids[2]
    for m in ("LLF", "EDF"):
        short = [P[m][i]["e_mission"] - P[m][i]["delivered"] for i in pri]
        put(f"SwimShort{m}Min", min(short), 1, "kWh", f"min {m} mission shortfall of the Fig. 5 priority EVs")
        put(f"SwimShort{m}Max", max(short), 1, "kWh", f"max {m} mission shortfall of the Fig. 5 priority EVs")
    for nm, m in (("Aqps", "AQPS-RT-ET"), ("LLF", "LLF"), ("EDF", "EDF")):
        e = P[m][npr]
        put(f"SwimNP{nm}", 100 * min(1.0, e["delivered"] / e["e_session"]), 0, "%",
            f"session % of the Fig. 5 non-priority EV ({m})")
    put("SwimNPPreempt", P["AQPS-RT-ET"][npr]["preempted"], 0, "",
        "preemptions of the Fig. 5 non-priority EV under AQPS-RT-ET")


def e2():
    d, put = from_runs("E2")
    for m in ("LLF", "EDF", "AQPS-static", "AQPS-RT-ET"):
        r = C.one(d, case="case_1_breakdown", method=m)
        put(f"CaseOneMission{MW[m]}", r.mission_sufficiency_pct, 1, "%",
            f"mission_sufficiency_pct [case=case_1_breakdown, method={m}]")
    p = pd.read_csv(os.path.join(C.RES, "E2", "summary", "previews.csv"))
    put = from_file("results/E2/summary/previews.csv")
    put("CaseOneDowngradeDelta", C.one(p, case="case_1_breakdown", option="downgrade").cost_delta, 2, "$",
        "cost_delta [case=case_1_breakdown, option=downgrade]")


def e3():
    d, put = from_runs("E3")
    put("EThreeSeeds", d.seed.nunique(), 0, "", "number of seeds")
    mu = d.groupby("method").unit_cost_per_kwh.mean()
    put("EThreeUnitSpreadPct", 100 * (mu.max() / mu.min() - 1), 1, "%",
        "100*(max/min - 1) of per-method mean unit_cost_per_kwh")
    for m in ("LLF", "EDF", "MPC-only", "AQPS-static", "AQPS-RT-ET"):
        x = d[d.method == m]
        for col, nm, dd in [("mission_sufficiency_pct", "Mission", 1), ("nonpriority_fulfil_pct", "NonPri", 1),
                            ("unit_cost_per_kwh", "UnitCost", 4)]:
            mu, h = C.ci95(x[col])
            put(f"EThree{nm}{MW[m]}", mu, dd, "", f"mean {col} [method={m}]")
            put(f"EThree{nm}CI{MW[m]}", h, dd, "", f"95% t half-width {col} [method={m}]")
        put(f"EThreeMissSeeds{MW[m]}", int((x.mission_sufficiency_pct < 100).sum()), 0, "seeds",
            f"count(mission_sufficiency_pct < 100) [method={m}]")


def e5():
    d, put = from_runs("E5")
    a = d[d.part == "a_et_vs_every_step"]
    l2, tot, dn, dc = [], [], [], []
    for _, g in a.groupby(["fleet_size", "scenario"]):
        rt, et = C.one(g, method="AQPS-RT"), C.one(g, method="AQPS-RT-ET")
        l2.append(100 * (1 - et.l2_solves / rt.l2_solves))
        tot.append(100 * (1 - et.total_solves / rt.total_solves))
        dn.append(abs(et.nonpriority_fulfil_pct - rt.nonpriority_fulfil_pct))
        dc.append(abs(1000 * (et.unit_cost_per_kwh - rt.unit_cost_per_kwh)))
    put("LTwoRedMin", min(l2), 0, "%", "min over fleet x scenario of 100*(1 - L2 solves ET/RT) [part=a]")
    put("LTwoRedMax", max(l2), 0, "%", "max ... L2 solves [part=a]")
    put("TotRedMin", min(tot), 0, "%", "min ... total solves [part=a]")
    put("TotRedMax", max(tot), 0, "%", "max ... total solves [part=a]")
    put("ETMaxDeltaNonPri", max(dn), 2, "pp", "max |RT-ET - RT| nonpriority_fulfil_pct [part=a]")
    put("ETMaxDeltaCostMWh", max(dc), 2, "$/MWh", "max |RT-ET - RT| unit cost x1000 [part=a]")
    b = d[d.part == "b_tmax_sweep"].sort_values("t_max_steps")
    put("TmaxLTwoFirst", int(b.l2_solves.iloc[0]), 0, "", "l2_solves at smallest T_max [part=b]")
    put("TmaxLTwoLast", int(b.l2_solves.iloc[-1]), 0, "", "l2_solves at largest T_max [part=b]")
    c = d[(d.part == "c_scalability") & (d.method == "AQPS-RT-ET")]
    big = c[c.fleet_size == 180]
    put("ScalMeanMsMin", big.l2_solve_ms_mean.min(), 0, "ms", "min l2_solve_ms_mean [part=c, 180 EVs, RT-ET]")
    put("ScalMeanMsMax", big.l2_solve_ms_mean.max(), 0, "ms", "max l2_solve_ms_mean [part=c, 180 EVs, RT-ET]")
    put("ScalPNinetyFiveMax", big.l2_solve_ms_p95.max(), 0, "ms", "max l2_solve_ms_p95 [part=c, 180 EVs, RT-ET]")
    g = d[d.part == "c_scalability"]
    low = g[(g.method == "AQPS-RT-ET") & (g.ratio < 4)]
    put("ScalNonPriRTETLowMin", low.nonpriority_fulfil_pct.min(), 1, "%",
        "min nonpriority_fulfil_pct [part=c, ratio in {2,3}, AQPS-RT-ET]")
    put("ScalNonPriRTETLowMax", low.nonpriority_fulfil_pct.max(), 1, "%",
        "max nonpriority_fulfil_pct [part=c, ratio in {2,3}, AQPS-RT-ET]")
    sv = [saving_pct(h) for _, h in g.groupby(["fleet_size", "ratio"])]
    put("ScalSaveMin", min(sv), 1, "%", "min 100*(1 - $/kWh RT-ET / LLF) [part=c]")
    put("ScalSaveMax", max(sv), 1, "%", "max 100*(1 - $/kWh RT-ET / LLF) [part=c]")
    for n in (45, 90, 180):
        for m in ("LLF", "AQPS-RT-ET"):
            r = C.one(g, fleet_size=n, ratio=4, method=m)
            put(f"ScalNonPri{MW[m]}{WORD[n]}RatioFour", r.nonpriority_fulfil_pct, 1, "%",
                f"nonpriority_fulfil_pct [part=c, fleet={n}, ratio=4, method={m}]")


def swept(d, param, value):
    """The E6 row of one swept value; value None is the config's null (eager preemption)."""
    d = d[d.param == param]
    return C.one(d[d.value.isna() if value is None else np.isclose(d.value, value)])


def e6():
    d, put = from_runs("E6_S2")
    for nm, v, shown in (("Eager", None, "null (eager)"), ("Two", 2.0, "2"), ("Three", 3.0, "3")):
        put(f"Delta{nm}NonPri", swept(d, "preempt_slack_h", v).nonpriority_fulfil_pct, 1, "%",
            f"nonpriority_fulfil_pct [param=preempt_slack_h, value={shown}]")
    put("ReserveTwentyMission", swept(d, "reserve_frac", 0.2).mission_sufficiency_pct, 1, "%",
        "mission_sufficiency_pct [param=reserve_frac, value=0.2]")

    d, put = from_runs("E6")
    for nm, v, shown in (("One", 1.0, "1"), ("Two", 2.0, "2"), ("Three", 3.0, "3"), ("Eager", None, "null (eager)")):
        put(f"Delta{nm}NonPriSThree", swept(d, "preempt_slack_h", v).nonpriority_fulfil_pct, 1, "%",
            f"nonpriority_fulfil_pct [param=preempt_slack_h, value={shown}]")
    a3 = d[d.param == "alpha3"]
    put("AlphaThreeNonPriMinSThree", a3.nonpriority_fulfil_pct.min(), 1, "%", "min nonpriority_fulfil_pct [param=alpha3]")
    put("AlphaThreeNonPriMaxSThree", a3.nonpriority_fulfil_pct.max(), 1, "%", "max nonpriority_fulfil_pct [param=alpha3]")
    put("KatcMissionMinSThree", d[d.param == "k_atc"].mission_sufficiency_pct.min(), 1, "%",
        "min mission_sufficiency_pct [param=k_atc, 22 EVSEs]")
    put("KatcDefaultMissionSThree", swept(d, "k_atc", 1.5).mission_sufficiency_pct, 1, "%",
        "mission_sufficiency_pct [param=k_atc, value=1.5, 22 EVSEs]")
    for nm, v in (("Fifteen", 0.15), ("Twenty", 0.2)):
        put(f"Reserve{nm}MissionSThree", swept(d, "reserve_frac", v).mission_sufficiency_pct, 1, "%",
            f"mission_sufficiency_pct [param=reserve_frac, value={v}]")
    put("ReserveTwentyEscalSThree", swept(d, "reserve_frac", 0.2).escalation_episodes, 0, "",
        "escalation_episodes [param=reserve_frac, value=0.2]")
    put("SensSoftSThree", d.soft_solves.sum(), 0, "", "sum soft_solves over all 28 S3 runs")


def e7():
    d, put = from_runs("E7")
    hi = d[d.priority_share >= 0.65]
    for m in ("AQPS-static", "AQPS-RT-ET", "LLF", "EDF", "MPC-only"):
        x = hi[hi.method == m]
        put(f"OverloadMissionMin{MW[m]}", x.mission_sufficiency_pct.min(), 1, "%",
            f"min mission_sufficiency_pct [priority_share>=0.65, method={m}]")
        put(f"OverloadMissionMax{MW[m]}", x.mission_sufficiency_pct.max(), 1, "%",
            f"max mission_sufficiency_pct [priority_share>=0.65, method={m}]")
    x = d[d.method == "AQPS-RT-ET"]
    put("OverloadUnitCostMinRTET", x.unit_cost_per_kwh.min(), 3, "$/kWh",
        "min unit_cost_per_kwh [all priority shares, method=AQPS-RT-ET]")
    put("OverloadUnitCostMaxRTET", x.unit_cost_per_kwh.max(), 3, "$/kWh",
        "max unit_cost_per_kwh [all priority shares, method=AQPS-RT-ET]")
    lo = d[d.priority_share <= 0.5]
    for nm, ms in (("LLFEDF", ["LLF", "EDF"]), ("MPC", ["MPC-only"])):
        x = lo[lo.method.isin(ms)]
        put(f"LowShareMissionMin{nm}", x.mission_sufficiency_pct.min(), 0, "%",
            f"min mission_sufficiency_pct [priority_share<=0.5, method in {ms}]")
        put(f"LowShareMissionMax{nm}", x.mission_sufficiency_pct.max(), 0, "%",
            f"max mission_sufficiency_pct [priority_share<=0.5, method in {ms}]")
    x = hi[hi.method == "AQPS-static"]
    put("OverloadSoftMinStatic", x.soft_solves.min(), 0, "", "min soft_solves [share>=0.65, AQPS-static]")
    put("OverloadSoftMaxStatic", x.soft_solves.max(), 0, "", "max soft_solves [share>=0.65, AQPS-static]")


def e4():
    days = C.pv_days()
    put = from_file("data/aemo_vic1_selected_days.json")
    nm = [dd["nmae_pct"] for dd in days["days"]]
    put("NmaeMin", min(nm), 1, "%", "min nmae_pct over the 6 selected days")
    put("NmaeMax", max(nm), 1, "%", "max nmae_pct over the 6 selected days")
    put("CandidateDays", days["metadata"]["n_candidate_weekdays"], 0, "", "metadata.n_candidate_weekdays")
    put("PVNormMW", days["metadata"]["normalisation_max_mw"], 0, "MW", "metadata.normalisation_max_mw")
    ref = next(dd for dd in days["days"] if dd["reference"])
    put("PVRefDate", ref["date"], 0, "", "date of the reference (50th percentile) day")
    put("PVRefNmae", ref["nmae_pct"], 1, "%", "nmae_pct of the reference day")
    hi = max(days["days"], key=lambda dd: dd["percentile"])
    put("PVOverForecastPct", 100 * (hi["energy_forecast_kwh_dayD"] / hi["energy_actual_kwh_dayD"] - 1), 0, "%",
        "100*(forecast/actual - 1) of day-D energy on the highest-percentile day")
    d, put = from_runs("E4")
    for n in (45, 90):
        sv = [saving_pct(d, fleet_size=n, pv_date=dd["date"]) for dd in days["days"]]
        put(f"EFourSaveMin{WORD[n]}", min(sv), 1, "%",
            f"min over days of 100*(1 - $/kWh RT-ET / LLF) [fleet={n}]")
        put(f"EFourSaveMax{WORD[n]}", max(sv), 1, "%",
            f"max over days of 100*(1 - $/kWh RT-ET / LLF) [fleet={n}]")


def provenance():
    with open(os.path.join(C.RES, "E1", "manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    put = from_file("results/E1/manifest.json")
    put("SimCommit", m["git_commit"][:7], 0, "", "git_commit (first 7)")
    put("MosekVersion", m["versions"]["mosek"], 0, "", "versions.mosek")
    put("CvxpyVersion", m["versions"]["cvxpy"], 0, "", "versions.cvxpy")
    put("CPUCores", m["machine"]["cpu_count"], 0, "", "machine.cpu_count")
    d, put = from_runs("E1")
    r = d[d.method == "AQPS-RT-ET"]
    put("EOneMeanMsMinRTET", r.l2_solve_ms_mean.min(), 0, "ms", 
        "min l2_solve_ms_mean [method=AQPS-RT-ET]")
    put("EOneMeanMsMaxRTET", r.l2_solve_ms_mean.max(), 0, "ms", 
        "max l2_solve_ms_mean [method=AQPS-RT-ET]")
    put("EOnePNinetyFiveMaxRTET", r.l2_solve_ms_p95.max(), 0, "ms", 
        "max l2_solve_ms_p95 [method=AQPS-RT-ET]")


def main():
    for fn in (e1, swim, e2, e3, e4, e5, e6, e7, provenance):
        fn()
    os.makedirs(C.OUT, exist_ok=True)
    with open(os.path.join(C.OUT, "numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:  # LF on every OS
        fh.write("% generated by postprocess/make_numbers.py -- do not edit by hand; map: numbers_map.csv\n")
        for r in REG:
            fh.write(f"\\newcommand{{{r['macro']}}}{{{r['value']}}}\n")
    with open(os.path.join(C.OUT, "numbers_map.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["macro", "value", "unit", "source", "expression"], lineterminator="\n")
        w.writeheader()
        w.writerows(REG)
    print(f"  numbers: {len(REG)} macros")


if __name__ == "__main__":
    main()

"""What each experiment runs. Parameters come from the `experiments` section of config/experiments.yaml."""

from dataclasses import dataclass, replace
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .disruptions import random_day, reassign_priority
from .inputs import Depot, load_depot, load_injections, load_pv_days, with_overrides
from .store import Experiment


@dataclass(frozen=True)
class Selection:
    """Command-line subset; None means everything in the config."""
    fleets: Optional[List[int]] = None
    scenarios: Optional[List[str]] = None
    methods: Optional[List[str]] = None
    n_seeds: Optional[int] = None


def _cases(x: Experiment, sel: Selection) -> Iterator[Tuple[Depot, str]]:
    """Every fleet and scenario of the experiment."""
    for size in sel.fleets or x.params["fleets"]:
        depot = load_depot(size, x.cfg)
        for scenario in sel.scenarios or x.params["scenarios"]:
            yield depot, scenario


def _random_days(x: Experiment, sel: Selection) -> Iterator[Tuple[int, Depot, List[Dict], Dict]]:
    """The E3 random days: (seed, depot, records, injections)."""
    p = x.cfg["experiments"]["E3"]
    depot = load_depot(p["fleet"], x.cfg)
    first, last = p["seeds"]
    for seed in list(range(first, last + 1))[:sel.n_seeds]:
        yield seed, depot, *random_day(depot.scenarios[p["scenario"]], seed, p["disruption"], depot.n_steps)


def e1(x: Experiment, sel: Selection) -> None:
    """Every method on the reference day."""
    for depot, scenario in _cases(x, sel):
        for method in sel.methods or x.params["methods"]:
            x.run(f"{method}_{scenario}_{depot.fleet_size}EV", method, depot.scenarios[scenario], depot,
                  {"scenario": scenario}, trace=True)


def e2(x: Experiment, sel: Selection) -> None:
    """Scripted operator injections, with the operator previews in previews.csv."""
    p = x.params
    depot = load_depot(p["fleet"], x.cfg)
    for case, inj in load_injections().items():
        for method in sel.methods or p["methods"]:
            x.run(f"{method}_{case}", method, depot.scenarios[p["scenario"]], depot,
                  {"scenario": p["scenario"], "case": case, "injection_type": inj["type"],
                   "injection_t": inj["time_idx"]},
                  trace=True, injections={inj["time_idx"]: [inj]})
    x.write_csv("previews.csv", [
        {"run_id": r["summary"]["run_id"], "case": r["summary"]["case"],
         "t": preview["t"], "trigger": preview["trigger"], "chosen": preview["chosen"], "option": o["option"],
         "horizon_cost": o["horizon_cost"], "cost_delta": o["cost_delta"], "soft": o["soft"],
         "n_priority": len(o["priority_ids"])}
        for r in x.results for preview in r["previews"] for o in preview["options"]])


def e3(x: Experiment, sel: Selection) -> None:
    """Random disruptions."""
    scenario = x.params["scenario"]
    for seed, depot, records, injections in _random_days(x, sel):
        for method in sel.methods or x.params["methods"]:
            x.run(f"{method}_{scenario}_seed{seed}", method, records, depot,
                  {"scenario": scenario, "seed": seed, "n_promotions": sum(map(len, injections.values()))},
                  injections=injections)


def e4(x: Experiment, sel: Selection) -> None:
    """Six real AEMO days, from a good to a poor PV forecast."""
    p = x.params
    for size in sel.fleets or p["fleets"]:
        depot = load_depot(size, x.cfg)
        for day in load_pv_days()["days"]:
            day_depot = replace(depot, pv_forecast=np.array(day["pv_forecast_kw"]),
                                pv_actual=np.array(day["pv_actual_kw"]))
            for method in sel.methods or p["methods"]:
                x.run(f"{method}_{size}EV_{day['date']}", method, depot.scenarios[p["scenario"]], day_depot,
                      {"scenario": p["scenario"], "pv_date": day["date"], "pv_percentile": day["percentile"],
                       "pv_nmae_pct": day["nmae_pct"]})


def e5(x: Experiment, sel: Selection) -> None:
    """(a) event-triggered vs every-step, (b) T_max sweep, (c) fleet size and EV:EVSE ratio."""
    p, s2 = x.params, "S2_Contention"
    for depot, scenario in _cases(x, sel):
        for method in p["methods"]:
            x.run(f"a_{method}_{scenario}_{depot.fleet_size}EV", method, depot.scenarios[scenario], depot,
                  {"part": "a_et_vs_every_step", "scenario": scenario})

    depot = load_depot(90, x.cfg)
    for t_max in p["t_max_sweep"]:
        x.run(f"b_tmax{t_max}", "AQPS-RT-ET", depot.scenarios[s2], depot,
              {"part": "b_tmax_sweep", "scenario": s2, "t_max_steps": t_max},
              cfg=with_overrides(x.cfg, {"event_trigger": {"t_max_steps": t_max}}))

    for size in p["scalability"]["fleets"]:
        depot = load_depot(size, x.cfg)
        for ratio in p["scalability"]["ratios"]:
            for method in p["scalability"]["methods"]:
                x.run(f"c_{method}_{size}EV_r{ratio}", method, depot.scenarios[s2],
                      replace(depot, n_evse=round(size / ratio)),
                      {"part": "c_scalability", "scenario": s2, "ratio": ratio})


def e6(x: Experiment, sel: Selection) -> None:
    """One-at-a-time sensitivity. The k_atc sweep uses fewer chargers, so that the ranking matters."""
    p = x.params
    depot = load_depot(p["fleet"], x.cfg)
    records = depot.scenarios[p["scenario"]]
    for param, section in (("alpha3", "optimizer"), ("alpha2", "optimizer"),
                           ("pv_dev_threshold_kw", "event_trigger"), ("preempt_slack_h", "layer1")):
        for value in p[param]:
            x.run(f"{param}_{value}", p["method"], records, depot, {"param": param, "value": value},
                  cfg=with_overrides(x.cfg, {section: {param: value}}))
    scarce = replace(depot, n_evse=round(p["fleet"] / p["k_atc_ratio"]))
    for value in p["k_atc"]:
        x.run(f"k_atc_{value}", p["method"], records, scarce,
              {"param": "k_atc", "value": value, "n_evse_override": scarce.n_evse},
              cfg=with_overrides(x.cfg, {"layer0": {"k_atc": value}}))
    for value in p["reserve_frac"]:
        x.run(f"reserve_{value}", p["method"], records, depot, {"param": "reserve_frac", "value": value},
              reserve_frac=value)


def e7(x: Experiment, sel: Selection) -> None:
    """Priority overload. The priority cohort is the daytime EVs that arrive closest to the median arrival
    of the scenario's own day-ahead priority EVs."""
    p = x.params
    depot = load_depot(p["fleet"], x.cfg)
    base = depot.scenarios[p["scenario"]]
    centre = float(np.median([r["arrival_idx"] for r in base if r["priority"] == "High"]))
    cohort = sorted((r for r in base if not r["overnight"]), key=lambda r: (abs(r["arrival_idx"] - centre), r["id"]))
    for share in p["shares"]:
        n_priority = round(len(base) * share)
        records = reassign_priority(base, {r["id"] for r in cohort[:n_priority]})
        for method in sel.methods or p["methods"]:
            x.run(f"{method}_{p['scenario']}_share{share}", method, records, depot,
                  {"scenario": p["scenario"], "priority_share": share, "n_priority_assigned": n_priority,
                   "cohort_centre_idx": centre})


def e8(x: Experiment, sel: Selection) -> None:
    """E1 without PV and BESS (thesis run S4-1)."""
    for depot, scenario in _cases(x, sel):
        zero = np.zeros(depot.n_steps)
        bare = replace(depot, pv_forecast=zero, pv_actual=zero, bess=zero)
        for method in sel.methods or x.params["methods"]:
            x.run(f"{method}_{scenario}_{depot.fleet_size}EV_noPVBESS", method, depot.scenarios[scenario], bare,
                  {"scenario": scenario, "pv_bess": False})


def e9(x: Experiment, sel: Selection) -> None:
    """Priority-first LLF on the E1 cases and on the E3 random days (thesis run S4-2)."""
    method = x.params["method"]
    for depot, scenario in _cases(x, sel):
        x.run(f"a_{method}_{scenario}_{depot.fleet_size}EV", method, depot.scenarios[scenario], depot,
              {"part": "a_main_cases", "scenario": scenario})
    scenario = x.cfg["experiments"]["E3"]["scenario"]
    for seed, depot, records, injections in _random_days(x, sel):
        x.run(f"b_{method}_{scenario}_seed{seed}", method, records, depot,
              {"part": "b_random_days", "scenario": scenario, "seed": seed}, injections=injections)


EXPERIMENTS = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7, "E8": e8, "E9": e9}

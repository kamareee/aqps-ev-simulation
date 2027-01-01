"""Changes to the day-ahead roster: scripted and random intra-day events, and reassigned priorities."""

from typing import Dict, List, Tuple

import numpy as np

from src.aqps import Vehicle

PRIORITY_W, NONPRIORITY_W = 3.8, 0.8   # trip criticality of (de)promoted vehicles


def apply_injection(inj: Dict, vehicles: Dict[str, Vehicle], t: int, pv_actual: np.ndarray) -> None:
    """Apply one intra-day event at step t to the vehicles and, for a PV shortfall, to pv_actual in place."""
    last_step = len(pv_actual) - 1
    typ = inj["type"]
    if typ == "vehicle_breakdown":
        v = vehicles[inj["promote_id"]]
        v.roster_priority = True
        v.trip_criticality_w = float(inj["new_w"])
        v.e_mission_kwh = v.energy_delivered + float(inj["new_mission_kwh"])
        v.e_session_kwh = max(v.e_session_kwh, v.e_mission_kwh)
        v.next_trip_kwh = max(v.next_trip_kwh, v.current_energy_kwh + float(inj["new_mission_kwh"])
                              - v.return_kwh - v.reserve_kwh)
        v.departure_idx = int(max(t + 1, inj["new_dep_idx"]))
    elif typ == "driver_unavailable":
        v = vehicles[inj["delay_id"]]
        v.departure_idx = int(min(last_step, v.departure_idx + int(inj["delay_steps"])))
        v.evening_return_idx = int(min(last_step, v.evening_return_idx + int(inj["delay_steps"])))
    elif typ == "roster_swap":
        a, b = vehicles[inj["swap_from_id"]], vehicles[inj["swap_to_id"]]
        a.roster_priority, b.roster_priority = False, True
        a.trip_criticality_w, b.trip_criticality_w = NONPRIORITY_W, max(b.trip_criticality_w, 4.0)
        b.next_trip_kwh, a.next_trip_kwh = a.next_trip_kwh, b.next_trip_kwh
        for v in (a, b):
            v.e_mission_kwh = max(0.0, v.mission_level_kwh - v.eod_soc_kwh)
            v.e_session_kwh = max(v.e_session_kwh, v.e_mission_kwh)
    elif typ == "promotion":
        v = vehicles[inj["id"]]
        v.roster_priority = True
        v.trip_criticality_w = max(v.trip_criticality_w, float(inj["new_w"]))
    elif typ == "pv_shortfall":
        pv_actual[t:t + int(inj["duration_steps"])] *= float(inj["pv_drop_factor"])
    else:
        raise ValueError(f"unknown injection type {typ!r}")


def random_day(records: List[Dict], seed: int, dcfg: Dict, n_steps: int) -> Tuple[List[Dict], Dict[int, List[Dict]]]:
    """Randomly shifted and rescaled records, plus random promotions as {step: [injection]}."""
    rng = np.random.default_rng(seed)
    recs, inj = [], {}
    for r in records:
        e = dict(r)
        sh = int(rng.integers(-dcfg["arrival_shift_steps"], dcfg["arrival_shift_steps"] + 1))
        e["arrival_idx"] = int(np.clip(e["arrival_idx"] + sh, 0, n_steps - 9))
        e["departure_idx"] = int(np.clip(e["departure_idx"] + sh, e["arrival_idx"] + 8, n_steps - 1))
        e["evening_return_idx"] = int(np.clip(e["evening_return_idx"] + sh, e["departure_idx"], n_steps - 1))
        # energy deviation s scales the next-trip energy and the session target; E_mission is
        # recomputed from the physical mission level so Eq. 10 and safe release (a) stay consistent
        s = float(rng.uniform(*dcfg["energy_scale"]))
        e["next_trip_kwh"] = round(e["next_trip_kwh"] * s, 3)
        e["e_session_kwh"] = round(min(e["e_session_kwh"] * s, e["battery_cap_kwh"] - e["eod_soc_kwh"]), 3)
        need = e["next_trip_kwh"] + e["return_kwh"] + e["reserve_kwh"] - e["eod_soc_kwh"]
        e["e_mission_kwh"] = round(min(e["e_session_kwh"], max(0.0, need)), 3)
        if e["priority"] == "Low" and not e.get("overnight") and rng.random() < dcfg["promotion_prob"]:
            hi = max(e["arrival_idx"] + 1, e["departure_idx"] - 4)
            tp = int(rng.integers(e["arrival_idx"], hi))
            inj.setdefault(tp, []).append({"type": "promotion", "id": e["id"], "new_w": PRIORITY_W})
        recs.append(e)
    return recs, inj


def reassign_priority(records: List[Dict], priority_ids: set) -> List[Dict]:
    """Copy of the records in which exactly `priority_ids` are priority vehicles."""
    return [{**r, "priority": "High", "trip_criticality_w": PRIORITY_W} if r["id"] in priority_ids
            else {**r, "priority": "Low", "trip_criticality_w": NONPRIORITY_W} for r in records]

"""Result record of one run: the summary row, per-vehicle outcomes, operator previews and the trace."""

from dataclasses import asdict
from typing import Callable, Dict, List, Optional

import numpy as np

from src.aqps import Vehicle

from .simulation import MISSION_TOL_KWH, Simulation

TIERS = ("off_peak", "shoulder", "peak")


def result_record(sim: Simulation, trace: bool) -> Dict:
    return {"summary": summary_row(sim), "per_ev": [_vehicle_outcome(v) for v in sim.vehicles.values()],
            "previews": [_preview(s.preview) for s in sim.steps if s.preview is not None],
            "trace": _trace(sim) if trace else None}


def summary_row(sim: Simulation) -> Dict:
    """One row of runs.csv (the column order is part of the committed format)."""
    dt, site_kw, steps = sim.dt, sim.depot.site_kw, sim.steps
    priority = [v for v in sim.vehicles.values() if v.roster_priority]
    others = [v for v in sim.vehicles.values() if not v.roster_priority]
    missions_met = [v.energy_delivered >= v.e_mission_kwh - MISSION_TOL_KWH for v in priority]
    e_priority = sum(v.energy_delivered for v in priority)
    e_others = sum(v.energy_delivered for v in others)
    e_total = e_priority + e_others

    gross, net = np.array(sim.gross_kw), np.array(sim.net_kw)
    cost = _cost_by_tier(sim, net)
    cost_total = sum(cost.values())
    peak_kw = float(gross.max())
    pv_used = float(np.minimum(sim.pv_actual, gross + np.maximum(0.0, -sim.depot.bess)).sum()) * dt
    pv_available = float(sim.pv_actual.sum()) * dt

    offline = sim.offline
    l2_ms = [ms for s in steps for ms in s.l2_ms] + ([offline.solve_ms] if offline else [])
    l0_solves = _total(steps, "l0_solves")
    l2_solves = _total(steps, "l2_solves") + (1 if offline else 0)
    preview_solves = _total(steps, "preview_solves")
    previews = [s.preview for s in steps if s.preview is not None]
    row = {
        "method": sim.method, "fleet_size": sim.depot.fleet_size, "n_evse": sim.depot.n_evse, "site_kw": site_kw,
        "n_priority": len(priority), "n_nonpriority": len(others),
        "mission_sufficiency_pct": round(100.0 * sum(missions_met) / len(priority), 3) if priority else 100.0,
        "mission_shortfall_kwh": round(sum(v.mission_remaining for v in priority), 3),
        "priority_session_fulfil_pct": round(_fulfilment_pct(priority), 3),
        "nonpriority_fulfil_pct": round(_fulfilment_pct(others), 3),
        "nonpriority_fulfil_22h_pct": round(_fulfilment_pct(others, lambda v: sim.evening_kwh[v.id]), 3),
        "nonpriority_jain": round(_jain_index(others), 4),
        "energy_priority_kwh": round(e_priority, 3), "energy_nonpriority_kwh": round(e_others, 3),
        "energy_total_kwh": round(e_total, 3), "grid_import_kwh": round(float(net.sum()) * dt, 3),
        "cost_total": round(cost_total, 4),
        "unit_cost_per_kwh": round(cost_total / e_total, 5) if e_total > 0 else None,
        **{f"cost_{tier}": round(cost[tier], 4) for tier in TIERS},
        "pv_used_kwh": round(pv_used, 3),
        "pv_self_consumption_pct": round(100.0 * pv_used / pv_available, 3) if pv_available > 0 else None,
        "peak_kw": round(peak_kw, 3), "load_factor": round(float(gross.mean() / peak_kw), 4) if peak_kw > 0 else None,
        "transformer_loading_pct": round(100.0 * peak_kw / site_kw, 3),
        "preemptions": _count(steps, "preempted"), "safe_releases": _count(steps, "safe_released"),
        "rotations": _count(steps, "rotated"), "escalation_episodes": _count(steps, "escalation_new"),
        "previews": len(previews), "extra_operator_cost": round(float(sum(p.extra_cost for p in previews)), 4),
        "l0_solves": l0_solves, "l2_solves": l2_solves, "preview_solves": preview_solves,
        "total_solves": l0_solves + l2_solves + preview_solves,
        "l2_solve_ms_mean": round(float(np.mean(l2_ms)), 3) if l2_ms else 0.0,
        "l2_solve_ms_p95": round(float(np.percentile(l2_ms, 95)), 3) if l2_ms else 0.0,
        "compute_ms_total": round(offline.solve_ms if offline else _total(steps, "compute_ms"), 2),
        "event_steps": sum(bool(s.event_reasons) for s in steps),
        "soft_solves": _total(steps, "soft_solves"), "eq10_infeasible_first": _total(steps, "infeasible_first"),
        "committed_infeasible": _total(steps, "committed_infeasible"), "nonoptimal_status": _total(steps, "nonoptimal"),
        "site_trims": len(sim.site_trims_kw), "site_trim_kw_max": round(max(sim.site_trims_kw, default=0.0), 6),
        "promoted_unservable": sim.promoted_unservable,
        "solver": sim.cfg["optimizer"]["solver"],
    }
    if offline:
        row.update(offline_status=offline.status, offline_integer=offline.integer, offline_soft=offline.soft,
                   offline_mip_gap_bound=offline.mip_gap, offline_relax_objective=offline.relax_objective,
                   offline_objective=offline.objective)
    return row


def _total(steps: List, attribute: str) -> float:
    return sum(getattr(s, attribute) for s in steps)


def _count(steps: List, attribute: str) -> int:
    return sum(len(getattr(s, attribute)) for s in steps)


def _cost_by_tier(sim: Simulation, net_kw: np.ndarray) -> Dict[str, float]:
    tariff, tou = sim.cfg["tariff"], sim.depot.tou
    return {tier: float((net_kw * tou)[np.isclose(tou, tariff[tier]["price"])].sum()) * sim.dt for tier in TIERS}


def _fulfilment_pct(group: List[Vehicle], delivered: Optional[Callable[[Vehicle], float]] = None) -> float:
    delivered = delivered or (lambda v: v.energy_delivered)
    requested = sum(v.e_session_kwh for v in group)
    return 100.0 * sum(min(delivered(v), v.e_session_kwh) for v in group) / requested if requested > 0 else 100.0


def _jain_index(group: List[Vehicle]) -> float:
    ratios = np.array([min(1.0, v.energy_delivered / v.e_session_kwh) for v in group])
    squares = (ratios ** 2).sum()
    return float(ratios.sum() ** 2 / (len(ratios) * squares)) if squares > 0 else 1.0


def _vehicle_outcome(v: Vehicle) -> Dict:
    return {"id": v.id, "roster_priority": v.roster_priority, "day_ahead_priority": v.day_ahead_priority,
            "arrival_idx": v.arrival_idx, "departure_idx": v.departure_idx, "e_session": v.e_session_kwh,
            "e_mission": v.e_mission_kwh, "delivered": round(v.energy_delivered, 4),
            "preempted": v.preempted_count, "rotated": v.rotated_count, "safe_released": v.safe_released}


def _preview(record) -> Dict:
    fields = asdict(record)
    return {k: fields[k] for k in ("t", "trigger", "chosen", "extra_cost", "options")}


def _trace(sim: Simulation) -> Dict:
    power: Dict[str, List[float]] = {}
    for t, step in enumerate(sim.steps):
        for vid, p in step.commands.items():
            power.setdefault(vid, [0.0] * sim.depot.n_steps)[t] = round(p, 4)
    return {"gross": [round(p, 4) for p in sim.gross_kw], "net": [round(p, 4) for p in sim.net_kw], "power": power,
            "connected": [s.connected for s in sim.steps], "priority": sim.priority,
            "reasons": [s.event_reasons for s in sim.steps]}

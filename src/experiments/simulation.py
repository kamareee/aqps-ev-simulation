"""The simulation loop: one method, one roster, one day. Only this module changes vehicle energy."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.aqps import SCHEDULERS, OfflineInfo, OfflineOptimal, StepInput, StepResult, Vehicle

from .disruptions import apply_injection
from .inputs import Depot

MISSION_TOL_KWH = 0.1
SITE_TOL_REL = 1e-3      # solver tolerance band on the site limit; larger excess is a hard error
PV_RAMP_STEPS = 8        # steps over which the persistence correction fades out
EVENING_HOUR = 22


@dataclass
class Simulation:
    """Everything observed in one run; metrics.py turns it into the result record."""
    method: str
    depot: Depot
    cfg: Dict
    vehicles: Dict[str, Vehicle]
    pv_actual: np.ndarray                                          # kW, after PV-shortfall injections
    steps: List[StepResult] = field(default_factory=list)
    gross_kw: List[float] = field(default_factory=list)
    net_kw: List[float] = field(default_factory=list)              # grid import
    priority: List[List[str]] = field(default_factory=list)        # present priority vehicles per step
    site_trims_kw: List[float] = field(default_factory=list)
    promoted_unservable: int = 0
    evening_kwh: Dict[str, float] = field(default_factory=dict)    # delivered by the end of the 22:00 step
    offline: Optional[OfflineInfo] = None

    @property
    def dt(self) -> float:
        return self.cfg["time"]["step_minutes"] / 60.0


def pv_forecast_window(forecast: np.ndarray, actual_now: float, t: int) -> np.ndarray:
    """Day-ahead forecast from step t, with a persistence correction of the ratio actual/forecast
    observed at t that decays linearly back to the day-ahead forecast. Identical for every method."""
    window = forecast[t:].copy()
    if window[0] > 0.5:
        ratio = np.clip(actual_now / window[0], 0.0, 1.5)
        w = np.clip(np.arange(window.size) / PV_RAMP_STEPS, 0.0, 1.0)
        window *= ratio + (1.0 - ratio) * w
    return window


def simulate(method: str, records: List[Dict], depot: Depot, cfg: Dict,
             injections: Optional[Dict[int, List[Dict]]] = None,
             reserve_frac: Optional[float] = None) -> Simulation:
    vehicles = {r["id"]: Vehicle.from_record(r, reserve_frac) for r in records}
    sim = Simulation(method, depot, cfg, vehicles, depot.pv_actual.copy())
    scheduler = SCHEDULERS[method](cfg, depot.n_evse, depot.site_kw)
    injections = injections or {}
    evening_step = int((EVENING_HOUR - cfg["time"]["start_hour"]) / sim.dt)

    if isinstance(scheduler, OfflineOptimal):      # perfect information: every injection is known up-front
        for t in sorted(injections):
            for inj in injections[t]:
                apply_injection(inj, vehicles, t, sim.pv_actual)
        injections = {}
        sim.offline = scheduler.solve(list(vehicles.values()), depot.tou, sim.pv_actual, depot.bess)

    for t in range(depot.n_steps):
        injected = injections.get(t, [])
        for inj in injected:
            apply_injection(inj, vehicles, t, sim.pv_actual)
            if inj["type"] == "promotion":
                sim.promoted_unservable += _out_of_reach(vehicles[inj["id"]], t, sim.dt)
        present = [v for v in vehicles.values() if v.arrival_idx <= t < v.departure_idx]
        pv_now = float(sim.pv_actual[t])
        step = scheduler.step(StepInput(
            t=t, present=present,
            arrivals=[v.id for v in present if v.arrival_idx == t],
            departures=[v.id for v in vehicles.values() if v.departure_idx == t],
            tou=depot.tou[t:], pv=pv_forecast_window(depot.pv_forecast, pv_now, t), bess=depot.bess[t:],
            pv_now=pv_now, injection=injected[-1] if injected else None))
        step.commands = _within_limits(sim, step.commands, t)
        for vid, p in step.commands.items():
            vehicles[vid].energy_delivered += p * sim.dt
        gross = sum(step.commands.values())
        sim.steps.append(step)
        sim.gross_kw.append(gross)
        sim.net_kw.append(max(0.0, gross - pv_now - depot.bess[t]))
        sim.priority.append(sorted(v.id for v in present if v.is_priority))
        if t == evening_step:
            sim.evening_kwh = {vid: v.energy_delivered for vid, v in vehicles.items()}
    return sim


def _out_of_reach(v: Vehicle, t: int, dt_h: float) -> bool:
    """The mission cannot be met even at full power from now until departure."""
    return v.mission_remaining > v.p_max_kw * max(0, v.departure_idx - t) * dt_h + MISSION_TOL_KWH


def _within_limits(sim: Simulation, commands: Dict[str, float], t: int) -> Dict[str, float]:
    """Clip to the vehicle limits; scale back a site-limit excess within solver tolerance, reject a larger one."""
    commands = {vid: sim.vehicles[vid].feasible_power(p, sim.dt) for vid, p in commands.items()}
    gross, limit = sum(commands.values()), sim.depot.site_kw
    if gross > limit * (1.0 + SITE_TOL_REL):
        raise RuntimeError(f"{sim.method}: site limit violated at t={t}: {gross:.4f} kW > {limit} kW")
    if gross > limit:
        sim.site_trims_kw.append(gross - limit)
        scale = limit / gross
        commands = {vid: p * scale for vid, p in commands.items()}
    return commands

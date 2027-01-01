"""
Online baselines (revision v3). All use the same EVSE count M and gross site limit P_site.

LLF      : non-preemptive EVSE occupancy (an EV keeps its EVSE until finished or departed);
           free EVSEs filled by least laxity; power allocated greedily in laxity order.
EDF      : as LLF but ordered by departure deadline.
Priority-LLF : LLF that knows the priority flags. Chargers are allocated by the AQPS Layer-1 rules
           (just-in-time preemption, Tier 1 and safe release, Tier 2; no Tier 3 rotation), power is
           given greedily to priority EVs first, then to the others, in laxity order. No optimiser,
           so it separates the effect of the priority rules from the effect of the optimiser.
MPC-only : the SAME Layer-2 optimizer and weights as AQPS, no priority set (no Eqs. 8, 10),
           FIFO non-preemptive admission, solved every step.
"""

import time
from typing import Dict, Iterable, Set, Tuple

from .interface import StepInput, StepResult
from .queue_manager import QueueManager, by_arrival, fill_free_chargers
from .tou_optimization import TOUOptimizer
from .vehicle import Vehicle


def greedy_power(ranked: Iterable[Vehicle], site_kw: float, dt_h: float) -> Dict[str, float]:
    """Full power to each vehicle in turn until the site limit is used up."""
    commands = {}
    for v in ranked:
        commands[v.id] = v.feasible_power(site_kw, dt_h)
        site_kw -= commands[v.id]
    return commands


class _GreedyScheduler:
    def __init__(self, cfg: Dict, n_evse: int, site_kw: float):
        self.M, self.site_kw = n_evse, site_kw
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.connected: Set[str] = set()

    def _rank(self, v: Vehicle, t: int) -> Tuple:
        raise NotImplementedError

    def step(self, obs: StepInput) -> StepResult:
        t0 = time.perf_counter()
        ranked = sorted((v for v in obs.present if not v.done), key=lambda v: self._rank(v, obs.t))
        self.connected &= {v.id for v in ranked}
        fill_free_chargers(self.connected, [v for v in ranked if v.id not in self.connected], self.M)
        commands = greedy_power([v for v in ranked if v.id in self.connected], self.site_kw, self.dt)
        return StepResult(commands, sorted(self.connected), compute_ms=(time.perf_counter() - t0) * 1000.0)


class LLFScheduler(_GreedyScheduler):
    def _rank(self, v, t):
        return v.laxity(t, self.dt), v.arrival_idx, v.id


class EDFScheduler(_GreedyScheduler):
    def _rank(self, v, t):
        return v.departure_idx, v.arrival_idx, v.id


class PriorityLLFScheduler:
    def __init__(self, cfg: Dict, n_evse: int, site_kw: float):
        self.site_kw = site_kw
        self.queue = QueueManager(cfg, n_evse)

    def step(self, obs: StepInput) -> StepResult:
        t0 = time.perf_counter()
        dt = self.queue.dt

        def by_laxity(v: Vehicle) -> Tuple:
            return v.laxity(obs.t, dt), v.arrival_idx, v.id

        for v in obs.present:
            v.is_priority = v.roster_priority and not v.safe_released
        conn, events = self.queue.assign(obs.t, obs.present, by_laxity, by_laxity, rotation=False)
        ranked = sorted(conn, key=lambda v: (not v.is_priority, v.laxity(obs.t, dt), v.id))
        return StepResult(greedy_power(ranked, self.site_kw, dt), sorted(self.queue.connected),
                          preempted=events.preempted, safe_released=events.safe_released,
                          escalation_new=events.escalation_new,
                          compute_ms=(time.perf_counter() - t0) * 1000.0)


class MPCOnlyScheduler:
    def __init__(self, cfg: Dict, n_evse: int, site_kw: float):
        self.M = n_evse
        self.opt = TOUOptimizer(cfg, site_kw)
        self.connected: Set[str] = set()

    def step(self, obs: StepInput) -> StepResult:
        active = {v.id: v for v in obs.present if not v.done}
        self.connected &= set(active)
        waiting = sorted((v for v in active.values() if v.id not in self.connected), key=by_arrival)
        fill_free_chargers(self.connected, waiting, self.M)
        conn = [active[vid] for vid in sorted(self.connected)]
        res = self.opt.solve(obs.t, conn, (), obs.tou, obs.pv, obs.bess)
        plan = res.plan()
        out = StepResult({v.id: v.feasible_power(float(plan[v.id][0]), self.opt.dt) if plan else 0.0 for v in conn},
                         sorted(self.connected))
        if not res.empty:
            out.l2_solves, out.l2_ms, out.compute_ms = 1, [res.solve_ms], res.solve_ms
            out.nonoptimal = int(not res.ok)
        return out

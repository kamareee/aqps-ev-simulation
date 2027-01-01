"""
AQPS-v1: the method submitted to J. Energy Storage (EST-D-26-06112), ported to the v3 simulator.

Faithful to commit 0c33183 (src/aqps/queue_manager.py, tou_optimization.py, scheduler.py) except:
  * the energy double-count bug is removed (the runner applies commands once, for every method);
  * the gross site limit sum_i x_it <= P_site is added so that every method faces the same network
    constraint (plan hard constraint 4). The original net-import limit P_grid <= P_site is kept.
Layer 1: sort by (operator flag, arrival), keep top M every step (EVs stay plugged until departure),
         drop lowest-ranked while sum of priority minimum rates > site + PV + BESS.
Layer 2: soft QP, 12-step horizon: min sum(price*P_grid) + 0.1*sum(P_grid^2) + 1000*sum(slack).
"""

import time
from typing import Dict

import cvxpy as cp

from .interface import StepInput, StepResult
from .solver import OK, solve_problem
from .vehicle import Vehicle

HORIZON = 12


class AQPSv1Scheduler:
    def __init__(self, cfg: Dict, n_evse: int, site_kw: float):
        self.M, self.site_kw = n_evse, site_kw
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.solver = cfg["optimizer"]["solver"]

    def _min_rate(self, v: Vehicle, t: int) -> float:
        return min(v.p_max_kw, v.session_remaining / ((v.departure_idx - t) * self.dt))

    def step(self, obs: StepInput) -> StepResult:
        t = obs.t
        for v in obs.present:
            v.is_priority = v.day_ahead_priority
        cand = sorted(obs.present, key=lambda v: (not v.is_priority, v.arrival_idx, v.id))[:self.M]
        cap = self.site_kw + obs.pv[0] + obs.bess[0]
        while cand and sum(self._min_rate(v, t) for v in cand if v.is_priority) > cap:
            cand.pop()
        out = StepResult(connected=[v.id for v in cand])
        active = [v for v in cand if not v.done]
        if not active:
            return out

        H = min(HORIZON, len(obs.tou))
        P_ev = cp.Variable((len(active), H), nonneg=True)
        P_grid = cp.Variable(H)
        slack = cp.Variable(len(active), nonneg=True)
        cons = [P_grid + obs.pv[:H] + obs.bess[:H] == cp.sum(P_ev, axis=0), P_grid <= self.site_kw,
                cp.sum(P_ev, axis=0) <= self.site_kw]
        for i, v in enumerate(active):
            dwell = min(H, v.departure_idx - t)
            cons += [P_ev[i, :] <= v.p_max_kw, cp.sum(P_ev[i, :dwell]) * self.dt >= v.session_remaining - slack[i]]
            if dwell < H:
                cons.append(P_ev[i, dwell:] == 0)
        obj = cp.sum(cp.multiply(obs.tou[:H], P_grid)) + 0.1 * cp.sum_squares(P_grid) + 1000 * cp.sum(slack)

        t0 = time.perf_counter()
        status = solve_problem(cp.Problem(cp.Minimize(obj), cons), self.solver)
        ms = (time.perf_counter() - t0) * 1000.0
        out.l2_solves, out.l2_ms, out.compute_ms = 1, [ms], ms
        if status in OK:
            out.commands = {v.id: max(0.0, float(P_ev.value[i, 0])) for i, v in enumerate(active)}
        else:
            out.nonoptimal = 1
        return out

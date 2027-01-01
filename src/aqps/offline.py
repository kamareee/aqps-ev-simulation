"""
Offline-Optimal: perfect-information bound for the online methods.

Same objective and constraints as Layer 2 over the whole window, with the exact EVSE-count limit via
binary z_it (sum_i z_it <= M, x_it <= xbar_i z_it) and Eq. 10 hard for roster-priority EVs (soft
fallback logged). Eq. 8 is omitted (it only restricts the online controller). Solved as an MIQP with
MOSEK under a time limit; the continuous relaxation is also solved to bound the optimality gap. Any
other solver (smoke tests) gets the relaxation only.
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cvxpy as cp
import numpy as np

from .interface import StepInput, StepResult
from .solver import OK, solve_problem
from .vehicle import Vehicle


@dataclass
class OfflineInfo:
    status: str
    integer: bool
    soft: bool
    objective: float
    solve_ms: float                          # the schedule itself, without the bound
    relax_objective: Optional[float] = None
    mip_gap: Optional[float] = None          # upper bound on the true MIP gap


class OfflineOptimal:
    """Call solve() once with the whole day, then step() replays the schedule."""

    def __init__(self, cfg: Dict, n_evse: int, site_kw: float):
        self.opt_cfg, self.offline_cfg = cfg["optimizer"], cfg["offline"]
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.M, self.site_kw = n_evse, site_kw
        self.schedule: Dict[str, np.ndarray] = {}

    def step(self, obs: StepInput) -> StepResult:
        commands = {v.id: float(self.schedule[v.id][obs.t]) for v in obs.present
                    if self.schedule[v.id][obs.t] > 1e-6}
        return StepResult(commands, sorted(commands))

    def solve(self, vehicles: List[Vehicle], tou, pv, bess) -> OfflineInfo:
        day = (vehicles, tou, pv, bess)
        integer = self.opt_cfg["solver"] == "MOSEK"
        t0 = time.perf_counter()
        soft = False
        problem, x = self._build(*day, integer, soft)
        status = self._solve(problem, integer)
        if status not in OK:
            soft = True
            problem, x = self._build(*day, integer, soft)
            status = self._solve(problem, integer)
        ok = status in OK
        info = OfflineInfo(status, integer, soft, objective=float(problem.value) if ok else float("nan"),
                           solve_ms=(time.perf_counter() - t0) * 1000.0)
        if integer and ok:
            relaxed, _ = self._build(*day, integer=False, soft=soft)
            if self._solve(relaxed, integer=False) in OK:
                info.relax_objective = float(relaxed.value)
                info.mip_gap = max(0.0, (info.objective - info.relax_objective) / abs(info.objective))
        powers = np.clip(x.value, 0.0, None) if ok else np.zeros((len(vehicles), len(tou)))
        self.schedule = {v.id: powers[i] for i, v in enumerate(vehicles)}
        return info

    def _solve(self, problem: cp.Problem, integer: bool) -> str:
        options = {"mosek_params": {"MSK_DPAR_MIO_MAX_TIME": float(self.offline_cfg["milp_time_limit_s"]),
                                    "MSK_DPAR_MIO_TOL_REL_GAP": float(self.offline_cfg["mip_rel_gap"])}}
        return solve_problem(problem, self.opt_cfg["solver"], **(options if integer else {}))

    def _build(self, vehicles: List[Vehicle], tou, pv, bess, integer: bool, soft: bool):
        o = self.opt_cfg
        T, N, dt = len(tou), len(vehicles), self.dt
        mask = np.zeros((N, T))
        for i, v in enumerate(vehicles):
            mask[i, v.arrival_idx:v.departure_idx] = 1.0
        pmax = np.array([v.p_max_kw for v in vehicles])
        sess = np.array([v.e_session_kwh for v in vehicles])
        miss = np.array([min(v.e_mission_kwh, v.e_session_kwh) for v in vehicles])
        pri = np.array([v.roster_priority for v in vehicles])
        x = cp.Variable((N, T), nonneg=True)
        z = cp.Variable((N, T), boolean=True) if integer else cp.Variable((N, T))
        g = cp.Variable(T, nonneg=True)
        P = cp.sum(x, axis=0)
        deliv = cp.sum(x, axis=1) * dt
        cons = [x <= cp.multiply(pmax[:, None], z), z <= mask, P <= self.site_kw,
                cp.sum(z, axis=0) <= self.M, deliv <= sess, g >= P - pv - bess]
        if not integer:
            cons.append(z >= 0)
        obj = (o["alpha1"] * cp.sum(cp.multiply(tou, g)) * dt
               + o["alpha2"] * cp.square(cp.sum(sess - deliv)) + o["alpha3"] * cp.sum_squares(P))
        if pri.any():
            if soft:
                short = cp.pos(miss[pri] - deliv[pri])
                obj = obj + o["mission_soft_weight"] * o["alpha2"] * cp.square(cp.sum(short))
            else:
                cons.append(deliv[pri] >= miss[pri])
        return cp.Problem(cp.Minimize(obj), cons), x

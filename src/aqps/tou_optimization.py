"""
Layer 2: receding-horizon convex QP, Eqs. (1)-(10) of the manuscript.

  min  a1 * sum_t C_t * g_t * dt                                   (Eq. 2, net grid import)
     + a2 * ( sum_i (E_sess_i - sum_t x_it dt) )^2                 (Eq. 3, aggregate non-completion)
     + a3 * sum_t ( sum_i x_it )^2                                  (Eq. 4, Tikhonov regulariser)
  s.t. g_t >= 0, g_t >= sum_i x_it - PV_t - BESS_t                  (epigraph of max(0, .) in Eq. 2)
       sum_i x_it <= P_site                                         (Eq. 6; Eq. 5 with L = 1)
       0 <= x_it <= xbar_i inside the dwell window, 0 outside       (Eq. 7)
       x_it >= x_min profile for priority EVs until E_mission covered (Eq. 8)
       sum_t x_it dt <= E_sess_i            for all connected i     (Eq. 9, also battery headroom)
       sum_t x_it dt >= E_mission_i         for priority i (HARD)   (Eq. 10)

Horizon H_k = max_i (d_i - k) over the connected set (reaches every departure).
Decision variables: x (EV powers) and the auxiliary epigraph variable g (net import).
Solver comes from config; there is no silent fallback. If Eq. 10 is infeasible the result
has status 'infeasible' and the caller decides (re-run Layer 0, or the logged soft mode).
"""

import time
from dataclasses import dataclass, field
from typing import Collection, Dict, List

import cvxpy as cp
import numpy as np

from .solver import OK, solve_problem
from .vehicle import Vehicle


@dataclass
class OptResult:
    status: str
    ids: List[str]
    schedule: np.ndarray            # (n, H) kW
    horizon: int
    solve_ms: float = 0.0           # wall time incl. CVXPY canonicalisation
    mission_shortfall: Dict[str, float] = field(default_factory=dict)   # kWh per priority EV

    @property
    def ok(self) -> bool:
        return self.status in OK

    @property
    def empty(self) -> bool:
        """Nothing to schedule, so no solver was called."""
        return self.status == "empty"

    def plan(self) -> Dict[str, np.ndarray]:
        return dict(zip(self.ids, self.schedule)) if self.ok else {}


class TOUOptimizer:
    def __init__(self, cfg: Dict, site_kw: float):
        o = cfg["optimizer"]
        self.site_kw = float(site_kw)
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.a1, self.a2, self.a3 = o["alpha1"], o["alpha2"], o["alpha3"]
        self.x_min = o["x_min_priority_kw"]
        self.solver = o["solver"]
        self.mission_soft_weight = o["mission_soft_weight"]
        if self.solver not in cp.installed_solvers():
            raise RuntimeError(f"Solver {self.solver} not installed (installed: {cp.installed_solvers()}). "
                               f"Install/licence it or set optimizer.solver explicitly in config.")

    def _minimum_profile(self, mission_kwh: float, p_max_kw: float, dwell: int, horizon: int) -> np.ndarray:
        """Eq. 8: x_min from now until the mission energy is covered; the last step takes the remainder."""
        profile = np.zeros(horizon)
        rate = min(self.x_min, p_max_kw)
        full_steps = int(np.floor(mission_kwh / (rate * self.dt) + 1e-9))
        profile[:min(full_steps, dwell)] = rate
        if full_steps < dwell:
            profile[full_steps] = max(0.0, mission_kwh - full_steps * rate * self.dt) / self.dt
        return profile

    def solve(self, t: int, vehicles: List[Vehicle], priority_ids: Collection[str], tou: np.ndarray,
              pv: np.ndarray, bess: np.ndarray, soft: bool = False) -> OptResult:
        """Schedule `vehicles` from step t; tou/pv/bess start at step t. `soft` moves Eq. 10 into the
        objective (logged fallback) and drops Eq. 8."""
        t0 = time.perf_counter()
        n, dt = len(vehicles), self.dt
        if n == 0:
            return OptResult("empty", [], np.zeros((0, 0)), 0)
        H = min(len(tou), max(1, max(v.departure_idx for v in vehicles) - t))

        sess = np.array([v.session_remaining for v in vehicles])
        miss = np.array([min(v.session_remaining, v.mission_remaining) for v in vehicles])
        pri = np.array([v.id in priority_ids for v in vehicles])
        x_max, x_min = np.zeros((n, H)), np.zeros((n, H))
        for i, v in enumerate(vehicles):
            dwell = max(0, min(H, v.departure_idx - t))
            x_max[i, :dwell] = v.p_max_kw
            if pri[i] and miss[i] > 1e-6 and not soft:
                x_min[i] = self._minimum_profile(miss[i], v.p_max_kw, dwell, H)
        x_min = np.minimum(x_min, x_max)

        x = cp.Variable((n, H))
        g = cp.Variable(H, nonneg=True)
        P = cp.sum(x, axis=0)
        deliv = cp.sum(x, axis=1) * dt
        cons = [x >= x_min, x <= x_max, P <= self.site_kw, deliv <= sess, g >= P - (pv[:H] + bess[:H])]
        obj = (self.a1 * cp.sum(cp.multiply(tou[:H], g)) * dt
               + self.a2 * cp.square(cp.sum(sess - deliv))
               + self.a3 * cp.sum_squares(P))
        if pri.any():
            if soft:
                short = cp.pos(miss[pri] - deliv[pri])
                obj = obj + self.mission_soft_weight * self.a2 * cp.square(cp.sum(short))
            else:
                cons.append(deliv[pri] >= miss[pri])

        status = solve_problem(cp.Problem(cp.Minimize(obj), cons), self.solver)
        res = OptResult(status, [v.id for v in vehicles], np.zeros((n, H)), H)
        if res.ok:
            res.schedule = np.clip(x.value, 0.0, x_max)
            delivered = res.schedule.sum(axis=1) * dt
            res.mission_shortfall = {v.id: max(0.0, miss[i] - delivered[i])
                                     for i, v in enumerate(vehicles) if pri[i]}
        res.solve_ms = (time.perf_counter() - t0) * 1000.0
        return res

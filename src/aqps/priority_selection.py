"""
Layer 0: real-time schedule-derived priority selection with an optimizer feasibility check.

ATC urgency (Eq. 12; Vepsalainen & Morton 1987):
    pi_i(t) = (w_i / p_i) * exp( -max(0, s_i) / (k * pbar) )
    p_i = E_mission_rem / xbar_i  (h, floored at one step dt for numerical safety)
    s_i = (d_i - t) * dt - p_i    (h)
Candidates : present, not finished, not safely released, and roster_priority or w_i >= w_min.
Committed  : connected priority EVs that still need mission energy. They are never demoted by
             Layer 0 (admitted EVs keep their guarantee); they are always part of the test set.
Test       : hard-Eq.-10 Layer-2 QP over committed + the first (M - |committed|) new candidates
             of the ATC-ranked prefix (exact for EVs that can be connected now).
Dwell test : a new candidate whose mission cannot be delivered before departure even at full rate
             (E_mission_rem > xbar * (d - t) * dt) is escalated directly and excluded from the
             ranking, so it cannot block feasible candidates ranked behind it.
Search     : full candidate set first (1 solve); bisection over the prefix length only if it fails.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from .interface import StepInput
from .tou_optimization import TOUOptimizer
from .vehicle import Vehicle


@dataclass
class L0Result:
    escalated_ids: List[str] = field(default_factory=list)
    solves: int = 0
    solve_ms: float = 0.0
    committed_infeasible: bool = False


class PrioritySelector:
    def __init__(self, cfg: Dict, optimizer: TOUOptimizer, n_evse: int):
        l0 = cfg["layer0"]
        self.opt = optimizer
        self.M = n_evse
        self.dt = optimizer.dt
        self.k = l0["k_atc"]
        self.w_min = l0["w_min_candidate"]
        self.tol = l0["feas_tol_kwh"]

    def score(self, vehicles: List[Vehicle], t: int) -> None:
        """Set the ATC urgency (Eq. 12) of every vehicle."""
        if not vehicles:
            return
        hours = [max(self.dt, v.mission_remaining / v.p_max_kw) for v in vehicles]
        mean_hours = float(np.mean(hours))
        for v, p in zip(vehicles, hours):
            slack = (v.departure_idx - t) * self.dt - p
            v.atc_score = (v.trip_criticality_w / p) * math.exp(-max(0.0, slack) / (self.k * mean_hours))

    def _is_candidate(self, v: Vehicle) -> bool:
        return not v.done and not v.safe_released and (v.roster_priority or v.trip_criticality_w >= self.w_min)

    def _dwell_ok(self, v: Vehicle, t: int) -> bool:
        return v.mission_remaining <= v.p_max_kw * (v.departure_idx - t) * self.dt + self.tol

    def select(self, obs: StepInput, connected_ids: Set[str]) -> L0Result:
        """Set is_priority on every present vehicle; report the candidates that could not be served."""
        self.score(obs.present, obs.t)
        met, committed, new = [], [], []
        for v in filter(self._is_candidate, obs.present):
            if v.mission_remaining <= self.tol:
                if v.is_priority:
                    met.append(v)
            elif v.is_priority and v.id in connected_ids:
                committed.append(v)
            else:
                new.append(v)
        new.sort(key=lambda v: (-v.atc_score, v.arrival_idx, v.id))
        hopeless = [v for v in new if not self._dwell_ok(v, obs.t)]   # escalated directly
        new = [v for v in new if self._dwell_ok(v, obs.t)]
        slots = max(0, self.M - len(committed))
        res = L0Result()

        def feasible(q: int) -> bool:
            test = committed + new[:q][:slots]
            if not test:
                return True
            r = self.opt.solve(obs.t, test, {v.id for v in test}, obs.tou, obs.pv, obs.bess)
            res.solves += 1
            res.solve_ms += r.solve_ms
            return r.ok and all(short <= self.tol for short in r.mission_shortfall.values())

        accepted = 0
        if new and feasible(len(new)):
            accepted = len(new)
        elif (new or committed) and not feasible(0):
            res.committed_infeasible = True   # committed EVs stay; all new ones escalate
        else:
            lo, hi = 1, len(new) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if feasible(mid):
                    accepted, lo = mid, mid + 1
                else:
                    hi = mid - 1

        chosen = {v.id for v in committed + met + new[:accepted]}
        for v in obs.present:
            v.is_priority = v.id in chosen
        res.escalated_ids = [v.id for v in new[accepted:] + hopeless]
        return res

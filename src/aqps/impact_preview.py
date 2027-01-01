"""
Operator impact preview (Parasuraman, Sheridan & Wickens 2000, "executes unless vetoed").

Three what-if Layer-2 solves over the connected set:
  recommended      : the Layer-0/1 priority set
  keep_all_urgent  : additionally promote the most urgent connected non-priority EV (business continuity)
  downgrade        : demote the least urgent priority EV whose mission is already met (or the least urgent)
The recommended option is applied provisionally; the scripted operator choice then replaces it.
Reported per option: horizon energy cost ($) and expected energy at departure for affected EVs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from .tou_optimization import TOUOptimizer
from .vehicle import Vehicle


@dataclass
class PreviewRecord:
    t: int
    trigger: str
    options: List[Dict] = field(default_factory=list)
    chosen: str = "recommended"
    extra_cost: float = 0.0
    solves: int = 0
    solve_ms: float = 0.0


class ImpactPreview:
    def __init__(self, optimizer: TOUOptimizer):
        self.opt = optimizer
        self.dt = optimizer.dt

    def _what_if(self, name: str, t: int, conn: List[Vehicle], priority_ids: Set[str], tou, pv, bess,
                 rec: PreviewRecord) -> Dict:
        for soft in (False, True):
            r = self.opt.solve(t, conn, priority_ids, tou, pv, bess, soft=soft)
            rec.solves += 1
            rec.solve_ms += r.solve_ms
            if r.ok:
                break
        H = r.horizon
        grid_kw = np.maximum(0.0, r.schedule.sum(axis=0) - pv[:H] - bess[:H])
        cost = float(np.sum(tou[:H] * grid_kw) * self.dt) if r.ok else float("nan")
        charged = r.schedule.sum(axis=1) * self.dt
        return {"option": name, "priority_ids": sorted(priority_ids), "horizon_cost": round(cost, 3), "soft": soft,
                "departure_energy_kwh": {v.id: round(v.current_energy_kwh + float(kwh), 2)
                                         for v, kwh in zip(conn, charged)}}

    def evaluate(self, t: int, trigger: str, conn: List[Vehicle], tou, pv, bess,
                 choice: str = "recommended") -> PreviewRecord:
        """Price the three options and apply the chosen priority set to `conn`."""
        base = {v.id for v in conn if v.is_priority}
        promotable = [v for v in conn if not v.is_priority and v.mission_remaining > 0]
        promote = {min(promotable, key=lambda v: (-v.atc_score, v.id)).id} if promotable else set()
        demotable = [v for v in conn if v.is_priority]
        demote = {min(demotable, key=lambda v: (v.mission_remaining > 1e-6, v.atc_score, v.id)).id} if demotable else set()

        rec = PreviewRecord(t=t, trigger=trigger)
        rec.options = [self._what_if(name, t, conn, ids, tou, pv, bess, rec)
                       for name, ids in (("recommended", base), ("keep_all_urgent", base | promote),
                                         ("downgrade", base - demote))]
        for o in rec.options:
            o["cost_delta"] = round(o["horizon_cost"] - rec.options[0]["horizon_cost"], 3)
        chosen = next(o for o in rec.options if o["option"] == choice)
        rec.chosen = choice
        rec.extra_cost = max(0.0, chosen["cost_delta"]) if np.isfinite(chosen["cost_delta"]) else 0.0
        for v in conn:
            v.is_priority = v.id in chosen["priority_ids"]
        return rec

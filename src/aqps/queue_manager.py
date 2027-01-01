"""
Layer 1: EVSE admission with safe release (revision v3).

Queues:  Q_act (connected priority EVs, FIFO by admission), Q_p (waiting priority EVs, ATC order),
         Q_n (non-priority EVs, FIFO by arrival).
Just-in-time preemption (config layer1.preempt_slack_h = delta): a waiting priority EV whose mission
slack (d - t) dt - E_mission_rem / xbar is still > delta waits for a naturally freed EVSE; Tiers 1-3
act only once its slack reaches delta (delta = null gives eager preemption, as in the submitted method).
When a waiting priority EV needs an EVSE and all M are occupied:
  Tier 1  Non-priority preemption: disconnect the connected non-priority EV with the largest laxity.
  Tier 2  Safe release (automatic): disconnect the connected priority EV that satisfies all of
          (a) E_curr >= E_trip + E_ret + r   and   E_mission met (Eq. 10 quantity)
          (b) E_further_today <= E_curr - (E_trip + E_ret + r)
          (c) xbar * (d_next_day - a_return) * dt >= E_next_day - surplus   (skipped for overnight EVs)
          choosing the largest surplus, then the latest departure. It leaves with >= mission energy.
  Tier 3  Guarded FIFO rotation (SIMULATED OPERATOR DECISION, stands in for the operator preview):
          from the head of Q_act, rotate out the first EV j with pi_new > margin * pi_j and
          (E_curr_j >= E_trip + E_ret + r  or  laxity_j > dt). If j has met its mission it becomes
          non-priority; otherwise it returns to Q_p with its priority.
  Tier 4  Otherwise disconnect nobody; the incoming EV waits and an escalation episode is opened.
Proposition 2 (no disconnection below mission energy) covers Tiers 1-2 (automatic tiers).
Rotations are counted separately; their effect appears in the mission-sufficiency metric.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from .vehicle import Vehicle

MISSION_TOL_KWH = 1e-3  # safe release requires E_mission met (same quantity as Eq. 10)

Order = Callable[[Vehicle], Tuple]


def by_arrival(v: Vehicle) -> Tuple:
    return v.arrival_idx, v.id


def by_atc(v: Vehicle) -> Tuple:
    return -v.atc_score, v.arrival_idx, v.id


def fill_free_chargers(connected: Set[str], waiting: Iterable[Vehicle], n_evse: int) -> None:
    """Connect waiting vehicles, in the given order, until every charger is taken."""
    for v in waiting:
        if len(connected) >= n_evse:
            break
        connected.add(v.id)


@dataclass
class AdmissionEvents:
    preempted: List[str] = field(default_factory=list)
    safe_released: List[str] = field(default_factory=list)
    rotated: List[str] = field(default_factory=list)
    escalation_new: List[str] = field(default_factory=list)
    waiting_priority: List[str] = field(default_factory=list)


class QueueManager:
    def __init__(self, cfg: Dict, n_evse: int):
        l1 = cfg["layer1"]
        self.preempt_slack_h: Optional[float] = l1["preempt_slack_h"]  # None = eager preemption
        self.margin = l1["rotation_margin"]
        self.M = n_evse
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.connected: Set[str] = set()
        self.q_act: List[str] = []
        self.open_escalations: Set[str] = set()

    def slack_reached(self, v: Vehicle, t: int) -> bool:
        """True once a waiting priority EV may no longer wait for a naturally freed EVSE."""
        return self.preempt_slack_h is None or v.mission_slack(t, self.dt) <= self.preempt_slack_h

    def safe_release_surplus(self, v: Vehicle) -> Optional[float]:
        """Energy above the mission level (kWh) if v passes conditions (a)-(c), else None."""
        surplus = v.current_energy_kwh - v.mission_level_kwh
        if surplus < -1e-6 or v.mission_remaining > MISSION_TOL_KWH:   # (a), physical level and Eq. 10 target
            return None
        if v.further_trips_today_kwh > surplus + 1e-6:                 # (b)
            return None
        if not v.overnight:                                            # (c)
            window_kwh = max(0, v.next_day_dep_idx - v.evening_return_idx) * self.dt * v.p_max_kw
            if window_kwh < v.next_day_req_kwh - surplus:
                return None
        return surplus

    def assign(self, t: int, present: List[Vehicle], priority_order: Order = by_atc,
               nonpriority_order: Order = by_arrival, safe_release: bool = True,
               rotation: bool = True) -> Tuple[List[Vehicle], AdmissionEvents]:
        """Update the connected set; the two orders rank the waiting priority and non-priority EVs."""
        events = AdmissionEvents()
        active = {v.id: v for v in present if not v.done}
        self.connected &= set(active)
        connected_priority = {vid for vid in self.connected if active[vid].is_priority}
        self.q_act = [vid for vid in self.q_act if vid in connected_priority]
        self.q_act += sorted(connected_priority - set(self.q_act))

        waiting = [v for v in active.values() if v.is_priority and v.id not in self.connected]
        for v in sorted(waiting, key=priority_order):
            if len(self.connected) < self.M:
                self._admit(v)
            elif not self.slack_reached(v, t):
                continue
            elif (self._preempt(active, t, events)
                  or (safe_release and self._safe_release(active, events))
                  or (rotation and self._rotate(v, active, t, events))):
                self._admit(v)
            else:                                                      # Tier 4
                if v.id not in self.open_escalations:
                    self.open_escalations.add(v.id)
                    events.escalation_new.append(v.id)
                events.waiting_priority.append(v.id)

        # close escalation episodes for EVs now connected, departed, or no longer priority
        self.open_escalations = {vid for vid in self.open_escalations - self.connected
                                 if vid in active and active[vid].is_priority}

        waiting = [v for v in active.values() if not v.is_priority and v.id not in self.connected]
        fill_free_chargers(self.connected, sorted(waiting, key=nonpriority_order), self.M)
        return [active[vid] for vid in sorted(self.connected)], events

    def _admit(self, v: Vehicle) -> None:
        self.connected.add(v.id)
        self.q_act.append(v.id)

    def _preempt(self, active: Dict[str, Vehicle], t: int, events: AdmissionEvents) -> bool:
        """Tier 1."""
        candidates = [active[vid] for vid in self.connected if not active[vid].is_priority]
        if not candidates:
            return False
        victim = max(candidates, key=lambda v: (v.laxity(t, self.dt), v.id))
        self.connected.remove(victim.id)
        victim.preempted_count += 1
        events.preempted.append(victim.id)
        return True

    def _safe_release(self, active: Dict[str, Vehicle], events: AdmissionEvents) -> bool:
        """Tier 2."""
        surplus = {vid: self.safe_release_surplus(active[vid]) for vid in self.q_act}
        candidates = [vid for vid in self.q_act if surplus[vid] is not None]
        if not candidates:
            return False
        vid = max(candidates, key=lambda vid: (surplus[vid], active[vid].departure_idx, vid))
        self._disconnect_priority(vid)
        active[vid].safe_released = True
        active[vid].is_priority = False
        events.safe_released.append(vid)
        return True

    def _rotate(self, incoming: Vehicle, active: Dict[str, Vehicle], t: int, events: AdmissionEvents) -> bool:
        """Tier 3 (simulated operator)."""
        for vid in self.q_act:
            head = active[vid]
            guard = (head.current_energy_kwh >= head.mission_level_kwh - 1e-6
                     or head.laxity(t, self.dt) > self.dt)
            if guard and incoming.atc_score > self.margin * head.atc_score:
                self._disconnect_priority(vid)
                head.rotated_count += 1
                if head.mission_remaining <= 1e-6:
                    head.is_priority = False
                events.rotated.append(vid)
                return True
        return False

    def _disconnect_priority(self, vid: str) -> None:
        self.connected.remove(vid)
        self.q_act.remove(vid)

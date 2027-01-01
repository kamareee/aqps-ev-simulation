"""
AQPS scheduler variants (revision v3).

  AQPS-static : day-ahead flags only; Layer 1 Tier 1 only; Layer 2 every step.
  AQPS-RT     : Layer 0 + Layer 1 (Tiers 1-4) + Layer 2 at EVERY step (time-triggered).
  AQPS-RT-ET  : same layers, run only on events (table below) + operator preview on injections.

Event routing for AQPS-RT-ET:
  event              Layer 0   Layer 1   Layer 2
  arrival             yes       yes      re-solve
  departure/finish    no        yes      re-solve
  operator injection  yes       yes      re-solve (+ preview)
  predicted shortfall yes       yes      re-solve   (connected priority EV under-planned, or a
                                                    waiting priority EV's mission slack <= delta)
  PV deviation        no        no       re-solve
  periodic T_max      no        no       re-solve
Without an event the next column of the cached plan is applied.
If hard Eq. 10 is infeasible: RT modes re-run Layer 0 + Layer 1 once; if still infeasible (always
the case for static) Layer 2 is solved in the logged soft mode (Eq. 10 moved into the penalty).
The scheduler never changes vehicle energy; the runner applies commands.
"""

from typing import Dict, List, Set

import numpy as np

from .impact_preview import ImpactPreview
from .interface import StepInput, StepResult
from .priority_selection import PrioritySelector
from .queue_manager import QueueManager, by_arrival, by_atc
from .tou_optimization import OptResult, TOUOptimizer
from .vehicle import Vehicle

MODES = ("AQPS-static", "AQPS-RT", "AQPS-RT-ET")
LAYER0_REASONS = {"every_step", "arrival", "injection", "shortfall"}
LAYER1_REASONS = LAYER0_REASONS | {"departure", "replan"}
SHORTFALL_TOL_KWH = 0.05


class AQPSScheduler:
    def __init__(self, cfg: Dict, n_evse: int, site_kw: float, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        self.realtime = mode != "AQPS-static"
        self.event_triggered = mode == "AQPS-RT-ET"
        self.trigger = cfg["event_trigger"]
        self.dt = cfg["time"]["step_minutes"] / 60.0
        self.site_kw = site_kw
        self.opt = TOUOptimizer(cfg, site_kw)
        self.selector = PrioritySelector(cfg, self.opt, n_evse)
        self.queue = QueueManager(cfg, n_evse)
        self.preview = ImpactPreview(self.opt)
        # cached Layer-2 plan: powers from step plan_t0 and the PV forecast it assumed (starts out of date)
        self.plan: Dict[str, np.ndarray] = {}
        self.plan_t0 = -self.trigger["t_max_steps"]
        self.plan_horizon = 0
        self.plan_pv = np.zeros(0)
        # unlike the queue's own episodes, these include the EVs escalated by Layer 0
        self.open_escalations: Set[str] = set()

    def step(self, obs: StepInput) -> StepResult:
        out = StepResult(event_reasons=self._events(obs) if self.event_triggered else ["every_step"])
        if out.event_reasons:
            if LAYER1_REASONS & set(out.event_reasons):
                conn = self._admit(obs, out, run_layer0=bool(LAYER0_REASONS & set(out.event_reasons)))
            else:
                conn = [v for v in obs.present if v.id in self.queue.connected]
            if self.event_triggered and conn:
                self._run_preview(obs, conn, out)
            res = self._optimise(obs, conn, out)
            self.plan, self.plan_t0, self.plan_horizon, self.plan_pv = res.plan(), obs.t, res.horizon, obs.pv
        out.commands = self._planned_commands(obs)
        out.connected = sorted(self.queue.connected)
        return out

    # ------------------------------------------------------------------ event trigger
    def _events(self, obs: StepInput) -> List[str]:
        conn = self.queue.connected
        offset = obs.t - self.plan_t0
        reasons = []
        if obs.arrivals:
            reasons.append("arrival")
        if conn & set(obs.departures) or any(v.done for v in obs.present if v.id in conn):
            reasons.append("departure")
        if obs.injection is not None:
            reasons.append("injection")
        if not self.plan or offset >= self.plan_horizon:
            reasons.append("replan")
        else:
            if any(self._mission_at_risk(v, obs.t) for v in obs.present):
                reasons.append("shortfall")
            if abs(obs.pv_now - self.plan_pv[offset]) > self.trigger["pv_dev_threshold_kw"]:
                reasons.append("pv_dev")
        if offset >= self.trigger["t_max_steps"]:
            reasons.append("periodic")
        return reasons

    def _mission_at_risk(self, v: Vehicle, t: int) -> bool:
        """A connected priority EV is under-planned, or a waiting one has reached the preemption slack."""
        if not v.is_priority or v.mission_remaining <= SHORTFALL_TOL_KWH:
            return False
        if v.id in self.queue.connected:
            planned = float(np.sum(self.plan[v.id][t - self.plan_t0:])) * self.dt if v.id in self.plan else 0.0
            return planned < v.mission_remaining - SHORTFALL_TOL_KWH
        # with eager preemption nobody waits for a slack threshold
        return self.queue.preempt_slack_h is not None and self.queue.slack_reached(v, t)

    # ------------------------------------------------------------------ layers
    def _admit(self, obs: StepInput, out: StepResult, run_layer0: bool) -> List[Vehicle]:
        """Layer 0 (or the day-ahead flags) and Layer 1."""
        escalated: List[str] = []
        if not self.realtime:
            for v in obs.present:
                v.is_priority = v.day_ahead_priority
        elif run_layer0:
            l0 = self.selector.select(obs, self.queue.connected)
            out.l0_solves += l0.solves
            out.compute_ms += l0.solve_ms
            out.committed_infeasible += int(l0.committed_infeasible)
            escalated = l0.escalated_ids
        else:
            self.selector.score(obs.present, obs.t)
        conn, events = self.queue.assign(obs.t, obs.present, by_atc if self.realtime else by_arrival,
                                         safe_release=self.realtime, rotation=self.realtime)
        out.preempted += events.preempted
        out.safe_released += events.safe_released
        out.rotated += events.rotated
        waiting = set(escalated) | set(events.waiting_priority)
        out.escalation_new += sorted(waiting - self.open_escalations)
        self.open_escalations = waiting
        return conn

    def _run_preview(self, obs: StepInput, conn: List[Vehicle], out: StepResult) -> None:
        if obs.injection is not None and self.trigger["preview_on_injection"]:
            trigger, choice = ",".join(out.event_reasons), obs.injection.get("operator_choice", "recommended")
        elif out.escalation_new and self.trigger["preview_on_escalation"]:
            trigger, choice = "escalation", "recommended"
        else:
            return
        out.preview = self.preview.evaluate(obs.t, trigger, conn, obs.tou, obs.pv, obs.bess, choice)
        out.preview_solves += out.preview.solves
        out.compute_ms += out.preview.solve_ms

    def _optimise(self, obs: StepInput, conn: List[Vehicle], out: StepResult) -> OptResult:
        """Layer 2, with the documented fallbacks if the hard Eq. 10 is infeasible."""
        res = self._layer2(obs, conn, out)
        if res.ok or res.empty:
            return res
        out.infeasible_first += 1
        if self.realtime:
            conn = self._admit(obs, out, run_layer0=True)
            res = self._layer2(obs, conn, out)
            if res.ok or res.empty:
                return res
        out.soft_solves += 1
        return self._layer2(obs, conn, out, soft=True)

    def _layer2(self, obs: StepInput, conn: List[Vehicle], out: StepResult, soft: bool = False) -> OptResult:
        active = [v for v in conn if not v.done]
        res = self.opt.solve(obs.t, active, {v.id for v in active if v.is_priority}, obs.tou, obs.pv, obs.bess, soft)
        if not res.empty:
            out.l2_solves += 1
            out.l2_ms.append(res.solve_ms)
            out.compute_ms += res.solve_ms
            out.nonoptimal += int(not res.ok)
        return res

    def _planned_commands(self, obs: StepInput) -> Dict[str, float]:
        offset = obs.t - self.plan_t0
        commands = {}
        for v in obs.present:
            if v.id in self.queue.connected and not v.done:
                planned = self.plan[v.id][offset] if v.id in self.plan and offset < self.plan_horizon else 0.0
                commands[v.id] = v.feasible_power(float(planned), self.dt)
        total = sum(commands.values())
        if total > self.site_kw + 1e-6:
            scale = self.site_kw / total
            commands = {vid: p * scale for vid, p in commands.items()}
        return commands

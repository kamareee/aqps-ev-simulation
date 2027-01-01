"""Adaptive Queuing-based Predictive Scheduling (AQPS), revision v3, and the methods it is compared with."""

from functools import partial

from .baselines import EDFScheduler, LLFScheduler, MPCOnlyScheduler, PriorityLLFScheduler
from .interface import StepInput, StepResult
from .legacy_v1 import AQPSv1Scheduler
from .offline import OfflineInfo, OfflineOptimal
from .scheduler import MODES, AQPSScheduler
from .vehicle import Vehicle

# method name (as used in config/experiments.yaml) -> constructor(cfg, n_evse, site_kw)
SCHEDULERS = {
    "LLF": LLFScheduler,
    "EDF": EDFScheduler,
    "Priority-LLF": PriorityLLFScheduler,
    "MPC-only": MPCOnlyScheduler,
    "Offline-Optimal": OfflineOptimal,
    "AQPS-v1": AQPSv1Scheduler,
    **{mode: partial(AQPSScheduler, mode=mode) for mode in MODES},
}

__all__ = ["SCHEDULERS", "OfflineInfo", "OfflineOptimal", "StepInput", "StepResult", "Vehicle"]

"""What every scheduler receives and returns at a control step."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .impact_preview import PreviewRecord
from .vehicle import Vehicle


@dataclass(frozen=True)
class StepInput:
    t: int
    present: List[Vehicle]
    arrivals: List[str]
    departures: List[str]
    tou: np.ndarray                  # $/kWh from step t onwards
    pv: np.ndarray                   # forecast kW from step t onwards
    bess: np.ndarray                 # kW from step t onwards, + discharge
    pv_now: float                    # measured kW at step t
    injection: Optional[Dict] = None


@dataclass
class StepResult:
    commands: Dict[str, float] = field(default_factory=dict)   # kW per vehicle
    connected: List[str] = field(default_factory=list)
    event_reasons: List[str] = field(default_factory=list)
    # solver effort
    l0_solves: int = 0
    l2_solves: int = 0
    preview_solves: int = 0
    soft_solves: int = 0
    l2_ms: List[float] = field(default_factory=list)
    compute_ms: float = 0.0
    nonoptimal: int = 0
    infeasible_first: int = 0
    committed_infeasible: int = 0
    # Layer-1 actions (vehicle ids)
    preempted: List[str] = field(default_factory=list)
    safe_released: List[str] = field(default_factory=list)
    rotated: List[str] = field(default_factory=list)
    escalation_new: List[str] = field(default_factory=list)
    preview: Optional[PreviewRecord] = None

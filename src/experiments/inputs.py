"""Committed inputs: configuration, fleets, PV days and operator injections."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "experiments.yaml"
PV_DAYS_PATH = ROOT / "data" / "aemo_vic1_selected_days.json"
INJECTIONS_PATH = ROOT / "data" / "operator_injections.json"
AEMO_CHECKSUMS_PATH = ROOT / "data" / "aemo_raw" / "checksums.csv"


def fleet_path(size: int) -> Path:
    return ROOT / f"simulation_data_{size}EVs.json"


def _load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config() -> Dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def with_overrides(cfg: Dict, overrides: Dict[str, Dict]) -> Dict:
    """Copy of cfg with {section: {field: value}} replaced."""
    cfg = copy.deepcopy(cfg)
    for section, fields in overrides.items():
        cfg[section].update(fields)
    return cfg


def load_fleet(size: int) -> Dict:
    return _load_json(fleet_path(size))


def load_pv_days() -> Dict:
    return _load_json(PV_DAYS_PATH)


def load_injections() -> Dict[str, Dict]:
    return _load_json(INJECTIONS_PATH)


@dataclass(frozen=True)
class Depot:
    """One fleet with its chargers, site limit and exogenous profiles. Use dataclasses.replace for variants."""
    fleet_size: int
    n_evse: int
    site_kw: float
    scenarios: Dict[str, List[Dict]]     # scenario name -> vehicle records
    tou: np.ndarray                      # $/kWh per step
    pv_forecast: np.ndarray              # kW per step, day-ahead
    pv_actual: np.ndarray                # kW per step
    bess: np.ndarray                     # kW per step, + discharge, - charge

    @property
    def n_steps(self) -> int:
        return len(self.tou)


def load_depot(size: int, cfg: Dict) -> Depot:
    data, infra = load_fleet(size), cfg["fleets"][size]
    env = data["environment"]
    return Depot(fleet_size=size, n_evse=infra["n_evse"], site_kw=infra["site_kw"], scenarios=data["scenarios"],
                 tou=np.array(env["tou_tariff"], dtype=float),
                 pv_forecast=np.array(env["pv_forecast"], dtype=float),
                 pv_actual=np.array(env["pv_actual"], dtype=float),
                 bess=np.array(env["bess"], dtype=float))

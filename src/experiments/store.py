"""
Results on disk.

  results/<EXP>/manifest.json            git hash, config hash + snapshot, machine, versions, input hashes
  results/<EXP>/raw/<run_id>.json.gz     one file per run (summary, per-vehicle outcomes, optional trace)
  results/<EXP>/summary/runs.csv         one row per run (no aggregation; post-processing does that)
"""

import functools
import gzip
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .inputs import AEMO_CHECKSUMS_PATH, INJECTIONS_PATH, PV_DAYS_PATH, ROOT, Depot, fleet_path
from .metrics import result_record
from .simulation import simulate

CODE_PATHS = ("src", "run_all_experiments.py", "config", "data_generator.py")


class Experiment:
    """Runs and stores the runs of one experiment. Resumable: a cached raw file is loaded, not re-run."""

    def __init__(self, name: str, cfg: Dict, out_root: str, fresh: bool = False):
        self.name, self.cfg, self.fresh = name, cfg, fresh
        self.params = cfg["experiments"][name]
        self.dir = Path(out_root) / name
        self.results: List[Dict] = []

    def run(self, run_id: str, method: str, records: List[Dict], depot: Depot, meta: Dict,
            cfg: Optional[Dict] = None, trace: bool = False, **simulate_options) -> None:
        """Simulate (or load) one run; `meta` adds columns to its summary row."""
        path = self.dir / "raw" / f"{run_id}.json.gz"
        if path.exists() and not self.fresh:
            with gzip.open(path, "rt") as f:
                self.results.append(json.load(f))
            return
        t0 = time.perf_counter()
        result = result_record(simulate(method, records, depot, cfg or self.cfg, **simulate_options), trace)
        wall_s = round(time.perf_counter() - t0, 2)
        commit, dirty = git_state()
        result["summary"].update(**meta, run_id=run_id, wall_s=wall_s, git_commit=commit, git_dirty=dirty)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")     # an interrupted write must not look like a cached run
        with gzip.open(part, "wt") as f:
            json.dump(result, f, default=float)
        part.replace(path)
        print(f"  [{self.name}] {run_id}: {wall_s} s")
        self.results.append(result)

    def write_summary(self) -> None:
        self.write_csv("runs.csv", [r["summary"] for r in self.results])

    def write_csv(self, filename: str, rows: List[Dict]) -> None:
        folder = self.dir / "summary"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / filename, index=False)

    def write_manifest(self, options: Dict) -> None:
        path = self.dir / "manifest.json"
        # keep earlier invocations: resumed runs may come from an earlier commit (see git_commit in runs.csv)
        history = []
        if path.exists():
            old = json.loads(path.read_text())
            history = old["history"] + [{k: old[k] for k in ("git_commit", "git_dirty", "config_sha256",
                                                             "run_started", "versions")}]
        commit, dirty = git_state()
        manifest = {
            "experiment": self.name, "git_commit": commit, "git_dirty": dirty,
            "config_sha256": hashlib.sha256(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest(),
            "config": self.cfg, "run_started": datetime.now().isoformat(timespec="seconds"),
            "machine": {"os": platform.platform(), "processor": platform.processor(),
                        "machine": platform.machine(), "cpu_count": os.cpu_count()},
            "versions": {"python": platform.python_version(),
                         **{p: metadata.version(p) for p in ("numpy", "pandas", "cvxpy", "mosek")}},
            "inputs": {"pv_days_sha256": _sha256(PV_DAYS_PATH), "injections_sha256": _sha256(INJECTIONS_PATH),
                       "aemo_checksums_sha256": _sha256(AEMO_CHECKSUMS_PATH),
                       **{f"fleet_{size}_sha256": _sha256(fleet_path(size)) for size in self.cfg["fleets"]}},
            **options,
            "history": history,
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2))


@functools.lru_cache(maxsize=None)
def git_state() -> Tuple[str, bool]:
    """(commit, dirty) of the simulation code, read once: that is the code this process has loaded."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", *CODE_PATHS))
    except (OSError, subprocess.CalledProcessError):   # e.g. a downloaded zip
        return "unknown", True


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

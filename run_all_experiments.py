"""
Run the experiments E1-E9 (defined in src/experiments/definitions.py, parameters in config/experiments.yaml).
Runs are resumable: an existing raw file is loaded instead of re-run, unless --fresh is given.

Usage
  python run_all_experiments.py --exp all
  python run_all_experiments.py --exp E1 E4
  python run_all_experiments.py --exp E1 --fleet 45 --scenario S2_Contention --methods LLF AQPS-RT-ET
  python run_all_experiments.py --smoke --solver CLARABEL     # quick code check, writes results_smoke/
"""

import argparse
from dataclasses import asdict

from src.experiments.definitions import EXPERIMENTS, Selection
from src.experiments.inputs import load_config
from src.experiments.store import Experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["all"], choices=["all", *EXPERIMENTS])
    ap.add_argument("--fleet", nargs="+", type=int)
    ap.add_argument("--scenario", nargs="+")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--n-seeds", type=int)
    ap.add_argument("--solver", type=str.upper)
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true", help="E1, 45 EVs, S2 only, all methods -> results_smoke/")
    ap.add_argument("--fresh", action="store_true", help="recompute every run (ignore cached results/<EXP>/raw)")
    args = ap.parse_args()

    names = list(EXPERIMENTS) if "all" in args.exp else args.exp
    sel = Selection(args.fleet, args.scenario, args.methods, args.n_seeds)
    if args.smoke:
        args.out = "results_smoke"
        names = ["E1"] if "all" in args.exp else args.exp
        sel = Selection(args.fleet or [45], args.scenario or ["S2_Contention"], args.methods, args.n_seeds or 1)

    cfg = load_config()
    if args.solver:
        cfg["optimizer"]["solver"] = args.solver
    for name in names:
        print(f"=== {name} ===")
        experiment = Experiment(name, cfg, args.out, args.fresh)
        experiment.write_manifest({"selection": asdict(sel), "fresh": args.fresh})
        EXPERIMENTS[name](experiment, sel)
        experiment.write_summary()


if __name__ == "__main__":
    main()

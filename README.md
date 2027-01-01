# AQPS depot charging simulator (revision v3)

Simulation code, results and paper sources for AQPS, a schedule-aware real-time charging scheduler for
electric fleet depots. AQPS combines priority selection from the roster (Layer 0), charger admission with
safe release (Layer 1) and a receding-horizon convex QP (Layer 2). It is compared with LLF, EDF,
Priority-LLF, MPC-only and a perfect-information optimum on the same chargers and site limit.

## Run

MOSEK licence required, except for the smoke test.

```bash
uv sync                                                            # or: pip install -r requirements.txt
uv run python scripts/download_aemo_pv.py --start 2024-07 --end 2025-06   # ~0.4 GB from NEMWeb
uv run python scripts/prepare_aemo_pv.py                           # -> data/aemo_vic1_selected_days.json
uv run python data_generator.py                                    # -> simulation_data_{45,90,180}EVs.json
uv run python run_all_experiments.py --exp all                     # resumable; -> results/E1..E9
uv run --frozen python -m postprocess.build                        # -> paper/ figures, tables, numbers
uv run --frozen python manuscript/assemble.py                      # -> manuscript/build/
```

The prepared PV days, the fleets and the results are committed, so any step can be run on its own.
Quick code check without MOSEK: `uv run python run_all_experiments.py --smoke --solver CLARABEL`
(writes `results_smoke/`).

## Layout

| Path | Content |
|---|---|
| `config/experiments.yaml` | every simulation parameter |
| `src/aqps/` | the scheduler and the methods it is compared with (`SCHEDULERS` in `__init__.py` maps names to classes) |
| `src/experiments/` | inputs, simulation loop, metrics, results on disk, definitions of E1-E9 |
| `run_all_experiments.py` | command line for the experiments |
| `postprocess/` | paper figures, tables and quoted numbers from the committed results |
| `results/`, `paper/`, `manuscript/` | results, generated paper outputs, LaTeX sources |
| `docs/` | plan, review and the experiment-to-paper map (`results_map.md`) |
| `legacy/` | superseded code and documents, not used |

To add a method, write a class with `__init__(cfg, n_evse, site_kw)` and `step(StepInput) -> StepResult`,
and add it to `SCHEDULERS`. To add an experiment, add its parameters to the config and a function to
`src/experiments/definitions.py`.

MIT License, see `LICENSE`.

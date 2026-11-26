"""Run reconstruction in a terminal prompt (joint multimodal reconstructor).
Optional arguments can be found in inversefed/options.py

This CLI can recover the baseline experiments.

Phase-1 shim (docs/PHASE1_REFACTOR_PLAN.md §1.3): the former body lives in src/pipeline/attack_run.py and
runs here with variant='joint'. The CLI and YAML format are unchanged, so every run-*.sh keeps working; the
pre-refactor script is at tag tdsc-before-refactor-v1. New runs can use scripts/run_attack.py (Hydra).
"""
from src.pipeline.attack_run import main

if __name__ == "__main__":
    main(variant="joint")

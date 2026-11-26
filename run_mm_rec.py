"""Run reconstruction in a terminal prompt (unimodal clients / GradientReconstructor).
Optional arguments can be found in inversefed/options.py

This CLI can recover the baseline experiments.

Phase-1 shim (docs/PHASE1_REFACTOR_PLAN.md §1.3): the former body lives in src/pipeline/attack_run.py and
runs here with variant='mm' (plain true gradient, GradientReconstructor, labels passed for unimodal
clients). The CLI and YAML format are unchanged; the pre-refactor script is at tag tdsc-before-refactor-v1.
"""
from src.pipeline.attack_run import main

if __name__ == "__main__":
    main(variant="mm")

"""Phase-1 attack pipeline (docs/PHASE1_REFACTOR_PLAN.md §1.3).

  attack_run   the shared run loop, generated verbatim from run_joint_mm_rec.py with six `variant` edits;
               `main(variant)` is what the legacy shims call.
  hydra_run    `run_flat(flat_config, argv, variant)`: runs a Hydra-composed config through attack_run.

Deliberately no eager imports here, so the legacy shims import exactly what the original scripts imported.
"""

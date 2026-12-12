"""Code version tag that enters every run key (prep_experiments B4).

The run key must not change with every commit (docs / tooling commits change nothing a run computes), but MUST change
when the numbers an attack computes can change. Bump CODE_VERSION in the same commit as any change to the attack,
the victim, the metrics or a preset's resolved values that is not already visible in the resolved config. Finished runs
keep their old key, so aggregation never mixes versions inside a cell (scripts/exp/aggregate.py refuses it).

History:
  p2a-2026-12-10   Phase 2 + prep Phase A (B46 side, B52 ResNet patch gate, B53 GradViT patch form, V4 hash)
  p2c-2026-12-10   prep Phase C (F1 trace, F2 clip_schedule, F3 img_match_weight, F5 mult, F6 grp: subsets,
                   F7 defences, F8 DCBA removed, F9 caption ids)
  p2s-2026-12-11   speed stack (docs/speed_optimizations.md S5: one bump for the stack): fast_closure, clip_cache,
                   cublas_workspace_pin false, early_stop_gan_txt_plateau true (owner)
  p2y-2026-12-12   BigGAN class choice (src/attack/class_init.py: ys_screen, ys_tau_end on in paper presets) and the
                   X01 calibration (configs/budget/calibrated.yaml, early_stop_window 500) (owner)
"""
CODE_VERSION = "p2y-2026-12-12"

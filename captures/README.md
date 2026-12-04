# captures/ — verification captures (gitignored except this file)

Every behaviour-preserving change is proved by re-capturing the golden set and comparing it with the reference:

```bash
# WSL, censor env
python scripts/capture_golden.py --out captures/phase1/<step>_legacy --via legacy
python scripts/capture_golden.py --out captures/phase1/<step>_hydra  --via run_attack
python scripts/verify_refactor_equivalence.py golden captures/phase1/<step>_legacy > captures/phase1/<step>_legacy/EQUIV_REPORT.txt
```

- `../golden/` is the **reference baseline** (Phase 0, commit 528f595). It stays at the repo root because tests
  (`tests/config/test_adapter_equality.py`) and the golden presets (`golden/fixtures/data/`) read it. Never overwrite or
  delete it.
- This folder holds the proofs only. Layout: `captures/<phase>/<step>_<entry>/`, where `<entry>` is `legacy` (the
  legacy shim scripts `run_joint_mm_rec.py` / `run_mm_rec.py`) or `hydra` (`scripts/run_attack.py`). Each holds the 10 golden
  runs and its `EQUIV_REPORT.txt`. A capture of about 95 MB is cheap to recreate from its commit, so the owner may delete
  old ones (ask before an agent does).

| Folder | What it proves |
|---|---|
| `phase0/attempt1_invalid`, `phase0/attempt1_invalid_rerun` | first golden attempt: found B31, B32 and the Flickr fixture size; invalid as a baseline |
| `phase0/noise_floor` | re-capture of the unchanged code = IDENTICAL 10/10 (the comparison is exact) |
| `phase1/step3_*` … `phase1/step7_hydra` | each Phase-1 step / commit IDENTICAL 10/10 (see `docs/PHASE1_REFACTOR_PLAN.md` §6) |
| `phase2/b35_hydra` | B35 fix: every check identical except the `target_id` column of 134 result tables, which now equals `target_selection.json` (verifier says DIFFERENT 9/10 by design) |
| `phase2/b01_v2p_hydra` | Phase-2 v2 (B01 both modalities, B04/B05, B32, B33, B36) with the golden presets' `LEGACY_PINS`: vs `phase2/b35_hydra` every loss / score / result / metric table / image+text artifact identical; differs only in the new config keys (`config`, `config_m`, `table_configs.csv`) and the output path in `config.txt` (verifier says DIFFERENT 10/10 by design) |
| `phase2/b01_v2_hydra` | the same before `project` was pinned: GAN-based runs differ because the committed `project: true` now reaches the reconstructor (B36 finding) |
| `phase2/b01_probe_v2` | v2 closure probe, COCO, λ 0.1: CLIP gradient reaches the image (cos to CLIP-alignment direction +0.98…+1.00) and the text |
| `phase2/b01_sweep` | v2 λ sweep (0.01 / 0.1 / 0.3 / 1.0) for CXGIA and IG+MMGIA, CLIP-off references (GIFD, IG), determinism repeat (`lam0.1_repeat`); COCO ids 10, 20, 1 restart. Summary: `phase2/b01_sweep_eval.txt` |
| `phase2/b33_detcheck` | B33: the same short CXGIA run (COCO id 10, 260 steps) twice after the attention / area-resize fix: table_Metrics and all 52 reconstructions byte-identical |
| `phase2/phase2_v2_hydra` | final Phase-2 code (incl. the deterministic area resize) with `LEGACY_PINS`, vs `phase2/b35_hydra` |
| `phase2/b01_timing` | per-step cost: pre-fix behaviour vs determinism only vs the new defaults (1 target, 260 steps) |
| `phase2/b0203_tiny` | B02 / B03: tiny GIFD COCO run (id 10, `dcba.total=130`, 1 restart) with the new defaults (`new`), with only the old metric space (`legacy_metrics`, same reconstruction) and with the old ImageNet stats (`legacy_norm`) |
| `phase2/b0203_golden` | golden set with the legacy pins after B02 / B03 / B37: every loss, score, result, metric table and image identical to `phase2_v2_hydra`; only config bookkeeping differs (the two new pin keys, `CLIP_lambda_txt: same` in config_m) |
| `phase2/b01_final_hydra` | v1 (superseded by v2): B01, default `CLIP_grad_mode: legacy`: vs `phase2/b35_hydra` every loss / score / result / metric / artifact identical; differs only in the new `config_m` key and the output path in `config.txt` (verifier says DIFFERENT 10/10 by design) |
| `phase2/b01_hydra` | superseded (B01 code before the run loop passed the key; same result) |
| `phase2/b01_ref`, `b01_legacy`, `b01_image`, `b01_image_weights` | v1: B01 GPU benchmark: CXGIA + IG+MMGIA, CIFAR-100 MM ids 10, 11, 1 restart (`ref` = unchanged code ecd0e30); not a proof — GPU runs are not deterministic (B33). Summary: `phase2/b01_eval.txt` |
| `phase2/b01_probe2` | v1: B01 closure probe: the CLIP term's own gradient per optimised tensor and per mode |
| `phase2/b01_probe` | invalid (every mode silently ran `legacy`, ledger B36); kept for the record |
| `smoke/` | short GPU runs (env / data / id checks); not proofs |

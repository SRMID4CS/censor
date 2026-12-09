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
| `phase2/b11_tiny` | B11: CXGIA COCO id 10, d6, `dcba.total=1300`, 1 restart, fixed (`fixed`) vs pre-fix (`legacy_b11`); `conf_trace.json` = every (C_img, C_txt) the closure computed (traced from outside, no repo change). C_txt 0.9998 vs 0.9997 at the end; min(C) = C_img in 100 % of steps; ~8 GPU-min each |
| `phase2/b11_share` | B11 size: tiny CXGIA runs printing the `[B11]` share line (COCO d12, Flickr d6, CIFAR d6 with `dcba.mode=uniform`; `cifar_d6.log` = the B39 0-step crash) |
| `phase2/b11_golden` | golden set with the legacy pins after B11 / B10: every loss, score, result, init, RNG, model and true gradient identical to `b0203_golden`; only config bookkeeping differs (the new pin key `match_reachable_only` in config, config_m, table_configs.csv, config.txt) |
| `phase2/b12_golden` | golden set with the legacy pins after B12: every loss, score, result, init, RNG, model and true gradient identical to `b11_golden`; only config bookkeeping differs (the new pin key `image_norm_from_input`) |
| `phase2/b39_check` (+ `b39_check.log`) | B39 / B07 / B06: the CXGIA CIFAR-100 d6 run that crashed on 0-step layers (`dcba.total=13`, 1 target, `save_intermediate_at_txt=1`) now completes; text counter cumulative 0…12; `[B06]` line |
| `phase2/b07_golden` | golden set with the legacy pins after B07 / B39 / B06: identical to `b12_golden` in config, config_m, model, RNG, true gradient, init, every loss, score and result (all 10 runs); the verifier's only FAIL is `config.txt`, which records the capture's own output directory (`b12_golden` vs `b07_golden`) |
| `phase2/b38_golden` (+ `.equiv.txt`) | golden set with the legacy pins after B38 (`early_stop: 'none'`): every loss, score, result, init, RNG, model and true gradient identical to `b07_golden`; only config bookkeeping differs (the new keys `early_stop*` in config, config_m, table_configs.csv; the output path in config.txt) |
| `phase2/b38_wiring/*` (+ `*.log`) | B38 wiring, GPU, COCO id 10, d6, 2 restarts, toy budgets: CXGIA (`gan_*`, `dcba.total=260`) and IG+MMGIA (`free_*`, 200 steps) with `early_stop` none / trace / stop. Monitoring changes nothing: `free_none` = `free_trace` (16/16 files), `gan_none` = `gan_trace2` (85/85; only the extra `es_converged` folder). `gan_trace` (superseded): identical except `table_Metrics_Text`, because the convergence entry was LAST and the run loop scores the last entry's text → the entry now goes first. Stop runs (W 10 / 20, θ 0.5 / 0.9, P 3) fire convergence + snapshot, plateau → image-search stop (GAN) and per-side stop (GAN-free: restart 1's text ran on alone 144 → 148; loop ended at 148 of 200). `gan_stop` / `gan_stop2` (text window reset per layer): same events — with W = 10 both sides fire at the first check of a layer because the loss rises for ~10 steps after a layer change; the GAN text-alone tail was not reached |
| `phase2/b38_log/{cxgia,ig_mmgia}` (+ `.log`, `*_analysis.txt`) | B38 step 3, logging run (GPU, deterministic, `early_stop: trace`): COCO id 10, d6, 1 restart, full budgets (CXGIA 13000 steps, 94 min; IG+MMGIA 8000 / 8000, 62 min; run side by side). `epoch_0/early_stop_10.json` = per-step matching loss and C_m per optimiser. Analysis (scratchpad `b38_analyze.py`, `b38_layers.py`): the image plateau rule fires before each GIFD layer's end-of-layer anneal and before IG's lr decays; the text saturates early (F1 0.70 CXGIA / 1.0 IG); C_img ≤ 0.982. Numbers in ledger B38 |
| `phase2/b38v2_golden` (+ `.equiv.txt`) | golden set with the legacy pins after the B38 defaults were set (image runs its budget, `early_stop_img_plateau`, θ 0.975 / 0.995, P 50, W 1000): every loss, score, result, init, RNG, model and true gradient identical to `b38_golden`; only config_m (early_stop defaults, unused under `none`) and the output path in config.txt differ |
| `phase2/b38_cmp/{cxgia,ig_mmgia}` (+ `.log`, `step4_compare.txt`) | B38 step 4: the chosen defaults (`early_stop: stop`) on the step-3 setup (COCO id 10, d6, 1 restart, full budgets) vs `b38_log` (trace = no stopping). Wall −32 % on both; IG+MMGIA same quality; CXGIA image −0.5 dB PSNR from layer 4 on, the first layer after the text froze (numbers in ledger B38) |
| `phase2/b38v3_golden` (+ `.equiv.txt`) | golden set with the legacy pins after B38 option B (`early_stop_gan_txt_plateau`): identical to `b38v2_golden` in every loss, score, result, init, RNG, model and true gradient; only the new key in config_m and the output path in config.txt differ |
| `phase2/b38_optB/gan_stop` (+ `.log`, `cmp_vs_gan_trace2.txt`) | B38 option B: CXGIA toy stop run (COCO id 10, d6, 2 restarts, `dcba.total=260`, W 10, θ / P as `gan_trace2`): identical to `b38_wiring/gan_trace2` in all 88 files; the text plateaus are only logged while the image moves |
| `phase2/g3_golden` (+ `.equiv.txt`) | golden set with the legacy pins after Group 3 (B14 CSV writer, B16 `text_metrics`, B40 `text_convergence`): identical to `b38v3_golden` in every loss, score, result, init, RNG, model, true gradient and metric table (incl. `table_Metrics_Text.csv`); only the two new pin keys (config, config_m, table_configs.csv) and the output path in config.txt differ |
| `phase2/g3_check/{ig_oracle,cxgia_toy}` (+ `.log`) | Group 3 GPU checks with the new defaults, COCO id 10, d6: IG+MMGIA on the step-3 budget, 1 restart, `stop_at_text_perf_match=true` (ends at the exact match): B40 length 126 / exact 232 (legacy record 150 / 250), B16 BLEU / ROUGE 1.0; CXGIA `dcba.total=260`, 2 restarts: GAN-path B40 record of the reported restart, per-entry text columns |
| `phase2/b12_effect/{legacy,fixed}` (+ `b12_effect_*.log`) | golden G7 (unimodal CIFAR-100, GIFD, CPU) with the old divisor 32² vs the fixed 224²: `[B12]` log line; the image_norm term is ≈ 4e-7 (old) vs ≈ 8e-9 (fixed) against a matching loss of 0.15–0.3; the runs agree for the first logged layers, then diverge (toy budget) |
| `phase2/b01_final_hydra` | v1 (superseded by v2): B01, default `CLIP_grad_mode: legacy`: vs `phase2/b35_hydra` every loss / score / result / metric / artifact identical; differs only in the new `config_m` key and the output path in `config.txt` (verifier says DIFFERENT 10/10 by design) |
| `phase2/b01_hydra` | superseded (B01 code before the run loop passed the key; same result) |
| `phase2/b01_ref`, `b01_legacy`, `b01_image`, `b01_image_weights` | v1: B01 GPU benchmark: CXGIA + IG+MMGIA, CIFAR-100 MM ids 10, 11, 1 restart (`ref` = unchanged code ecd0e30); not a proof — GPU runs are not deterministic (B33). Summary: `phase2/b01_eval.txt` |
| `phase2/b01_probe2` | v1: B01 closure probe: the CLIP term's own gradient per optimised tensor and per mode |
| `phase2/b01_probe` | invalid (every mode silently ran `legacy`, ledger B36); kept for the record |
| `smoke/` | short GPU runs (env / data / id checks); not proofs |

# prep_experiments — Phase C report (method and analysis features)

**Status:** built and verified on the laptop, 2026-12-10. Nothing committed yet. CYBERSERVER1 (Phase B §3) is still
pending; Phase C did not need it.

**Owner decisions (2026-12-10).**
- The attacker neither knows about the defence nor adapts to it.
- CENSOR goes to the backlog (ledger B54). X16 uses the easy defences only.
- Fewer runs and less overhead are preferred.
- The recommended default stands for every other open question:
  - warmup ρ 0.1 / θ_on 0.9 (provisional);
  - CENSOR design → backlog;
  - MSGI pooled per victim;
  - the internal `dcba` key name is kept;
  - tracing is on but cheap.
- Q2 (how the prior-only cells are configured) is still open: §3.

F10 (batch > 1), F11 (trained victims) and F12 (image-only clients) are not in this round; they need a separate owner go.

## 1. Features

The tests are in `tests/attack/test_phase_c.py` (TC-*). The GPU smoke runs are in `captures/prep/phaseC/smoke/`:
d6, COCO id 10, 1 restart, tiny budgets.

| id | what | how to use | verified |
|---|---|---|---|
| F1 | **Trace** (ledger B50 fixed). `trace_<target>.jsonl` in the run's epoch folder, shipped as `export/trace.jsonl.gz`. Each line: raw and weighted terms (match, TV, patch, KLD, CLIP), λ, w_m, C_m, Q_m, the CLIP image–caption sim, total, wall. Optionally also LPIPS-VGG / PSNR / CLIP sim against the true image. | `trace_every` (paper presets **50**; golden 0). `trace_eval_every` (default **0**; X01 / X02 turn it on). | **Changes nothing:** trace off vs every step + eval every 13 gives identical metrics (104 columns) and identical PNGs (27 files). Off / every 50 / + eval at 1300 steps also gives identical metrics. **Overhead not measurable:** walls 502 / 491 / 485 s (noise). TC-F1 |
| F2 | **`clip_schedule`**: `none`, `constant`, `cosine_t`, `exp_conf`, `warmup_conf`, plus `legacy` (golden). `cwsf` and `cxgia` = `exp_conf`; `cwf` = `constant`. The loops pass `(t, T, layer, restart)` to the closure. Formulas: `src/attack/schedules.py`. | `attack.flat.clip_schedule=…`; warm-up: `clip_warmup_theta` 0.9 and `clip_warmup_rho` 0.1 | λ(t) per schedule: figure below. `exp_conf` uses the legacy code line, bit for bit (TC-F2). The smoke runs show cosine λ going 0.1 → 0.0004 over 26 steps and warm-up λ following the formula. |
| F3 | **Prior-only**: `img_match_weight` scales the image-side matching term; the text side is unchanged. | `attack.flat.img_match_weight=0` | Weight 0 → the image gradient from matching is exactly 0, and only the TV gradient remains. Weight 1 is bit-identical. Smoke E: trace `match_w` = 0. |
| F4 | **Leave-one-out switches** (config only):<br>−MSGI `img_indices=def txt_indices=def`<br>−CLIP `attack=gifd`<br>−CWSF `clip_schedule=constant`<br>−TV `total_variation=0`<br>−patch `patch_prior=0` | X10 def (Phase D) | All compose through the existing validators. The multiplier and schedule tests cover the new ones. |
| F5 | **Multipliers** `attack.mult.{clip, patch, tv, alpha, tau, theta_on}`, applied after composition (`src/config/legacy.py`). `clip` scales both sides; a CLIP weight ≤ 0 (term off) is never scaled. | `attack.mult.clip=3` | ×1 gives a byte-equal config, so the run key is shared with the base. ×3 scales exactly the mapped keys; an unknown name raises (TC-F5). |
| F6 | **Automated MSGI.**<br>**Subsets:** `grp:<group>+…` named parameter groups, resolved on the victim at run time (`src/attack/subsets.py`).<br>**Candidates:** `scripts/exp/msgi.py candidates` → `configs/msgi/candidates_<model>.yaml`. d6: the paper's four per modality. ResNet image: early (conv1/bn1/layer1), mid (layer2–3), late (layer4 + projection), all ResNet, def.<br>**Selection:** `msgi.py select` → `results/msgi_selection/<model>.json` + `configs/msgi/selected_<model>.yaml`, used as `+msgi=selected_<model>`. Image: lowest mean LPIPS. Text: fewest steps to a perfect caption (never = budget + 1). Pooled over datasets.<br>**Probes:** run on the proxy ids `configs/proxy_targets.yaml` (1003, 1023 … 1083), which do not overlap any evaluation, unrelated-caption or backlog id. | X05 / X06 defs (Phase D) | Real ResNet-d6 run with the `late` subset → `[resolve] … 17 parameter tensors`. Candidates written for d6 and ResNet-d6. Early / mid / late cover the ResNet exactly once (TC-F6). Ranking tests. |
| F7 | **Defences on the observed gradient only** (`src/defences/`; `defense.py` untouched).<br>`dp_gauss`: clip the whole gradient to C, add N(0, (zC)²).<br>`topk`: keep p % per layer.<br>The noise has its own seeded generator. The run record gets the defence, strength, C, seed and norms. C comes from `scripts/exp/defence_calibrate.py` (a seconds-long probe on the proxy ids) → `configs/defence/dp_clip.yaml`, read by `defence_clip: auto`. | `attack.flat.defence=dp_gauss attack.flat.defence_strength=1e-4` | **Calibrated d6:** C = 2.574 (COCO), 2.594 (Flickr30k), 2.700 (CIFAR). The per-target norms vary by < 5 %.<br>**Smoke:**<br>• topk 1 %: norm 2.56 → 2.01.<br>• dp z = 1e-4: norm 2.56 → 2.96, so the noise norm ≈ 0.58 C. This matches z·C·√d over all 33.4 M parameters (some of that noise lands on the BERT word table, which B11 already removes from matching).<br>**Tests:** z = 0 / p = 100 give identical output; the global random stream is untouched; the kept count is exact (TC-F7). |
| F8 | **DCBA removed** from the target presets and `cxgia`. `cxgia` = `cwsf` (same run key, TC-F8). `plan.py` refuses non-uniform GAN steps. `src/config/dcba.py` and T1 stay for golden and the floors. | — | T9 rewritten: every GAN preset uses `[1000]*13`. |
| F9 | **Caption id** in `target_selection.json`, `result.json` and the registry. | `targets.flat.unrelated_target_offset=5` | Smoke J: `target_ids [10]`, `caption_ids [15]`. |

**Plumbing.**
- `result.json` and the registry gain these fields: `caption_id`, `clip_schedule` (now the new key; the old one is
  `clip_conf_mode`), `img_match_weight`, `defence*`, `img_steps`/`txt_steps`, and the regulariser weights.
- `CODE_VERSION` is now `p2c-2026-12-10`. S0 was re-planned (15 new keys). The S0 rerun waits until the code is
  committed, because the runner refuses an uncommitted tree.

**Found and fixed during the smoke:** the legacy `print_indices_summary` crashed on a resolved (list) subset. The
joint reconstructor now passes it a label.

### λ(t) per schedule (synthetic C_min(t); λ0 0.1, α 2, ρ 0.1, θ_on 0.9)

![λ(t)](prep_phaseC_lambda_t.png)

Note for X02: with θ_on = 0.9, `warmup_conf` ends at a *higher* λ than `exp_conf` (it decays over the span 1 − θ_on
instead of over C ∈ [0, 1]). This follows from the formula and is expected; θ_on is reset from the X01 traces.

## 2. Checks

- **Tests:** 480 passed, 16 skipped (448 + 32 new). The T7 registry has the new DEFAULT_CONFIG keys and the new
  `_trace_line` method.
- **Golden via `run_attack`** (`captures/prep/golden_phaseC*`):
  - Against the Phase B capture, every numerical check passes in all 10 runs: true gradient, model, random state,
    init, losses, scores, results and metric CSVs.
  - The only differences are the reconstructor's settings record, which now shows the six new keys at their "off"
    defaults (`clip_schedule: legacy`, `img_match_weight 1.0`, `trace_every 0`, `trace_eval_every 0`, the two
    warm-up values), and `config.txt` (as in Phase B).
  - Against `golden/`, the differences are the same set as Phase A's (the legacy pins).
- **GPU used:** ≈ 0.6 h (mostly the three 1300-step overhead runs).

## 3. Open: Q2 in plain words (X09 "prior-only" cells)

A prior-only cell asks: *how much of the image comes from the priors (GAN, TV, patch, CLIP) without the image's
gradient?* Setting the matching weight to 0 (F3) removes the main channel. The image gradient still reaches the
result in two small ways:
- **λ(t) uses the confidence C_img.** CWSF scales λ by C_img, and C_img is computed from the image gradient, so the
  gradient still shapes how strongly CLIP pulls. A `constant` λ removes this.
- **Choosing among restarts.** With 4 restarts, the attack keeps the restart whose image best matches the gradient.
  That is a selection made with the gradient. With 1 restart there is nothing to choose.

**Decided (owner 2026-12-10):** the prior-only cells use `img_match_weight=0`, `clip_schedule=constant` and
`restarts=1`, so the image gets no gradient information at all. This is set in the X09 def (Phase D), not in code.

## 4. Next

Phase D: the EXPERIMENTS.md runbook plus experiment defs (X01 first). It is laptop-only; costs stay "from X01".
Cluster §3 runs whenever access works.

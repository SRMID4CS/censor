# Review implementations — investigation report

Spec: `docs/review_implementations.md`. Read-only investigation; no source, config or result changed.
Evidence tags: **[ran]** probe/test output · **[read]** code inspection at HEAD · **[doc]** taken from ROADMAP / EXPERIMENTS /
the owner's workbooks without re-checking. `path:line` = HEAD. Bare `:NNNN` = `inversefed/reconstruction_algorithms.py` at the tag.
Machine-readable copies of the three main tables: `docs/reviews/review_ledger_status.csv` (A2),
`docs/reviews/review_paper_impact.csv` (A3), `docs/reviews/review_experiment_readiness.csv` (X00–X16).

## 1. Header

| item | value |
|---|---|
| HEAD | `4d926a318b21c4c86dfab5e2d19dbe57f0e1f9e5` (branch `vm-alpha-FedCola`; tree clean except untracked `docs/review_implementations.md` and this folder) |
| baseline tag | `tdsc-before-refactor-v1` = `528f595` |
| date | 2026-12-09 |
| env | WSL2 Ubuntu, conda `censor`, Python 3.10.19, torch 2.11.0.dev20260107+cu128, pandas 1.5.3, RTX 5070 Ti Laptop 12 GB (sm_120) |
| tests | `python -m pytest tests -q` → **428 passed, 14 skipped** (72 s) [ran] `captures/review/p0_pytest.txt` |
| golden | HEAD capture (legacy pins) vs `golden/` (tag): **loss / score / result / init / RNG / model / true gradient bit-identical in 9/9 runs; G10 = the same B18 `UnboundLocalError`**. The verifier prints `DIFFERENT` only for bookkeeping: the 11 `LEGACY_PINS` keys (config, config_m), the B35 `target_id` fix (per-layer tables, noise-norm table: 11 → 10) and `table_configs.csv`. Vs the last Phase-2 capture `captures/phase2/g3_golden`: only `config.txt` (output path) differs [ran] `captures/review/golden_head.vs_{golden,g3}.txt` |

## 2. TL;DR

1. **Every paper number in Tables V–XVI and Figs 1, 4, 6 must be re-run.** Only Tables I–IV and Fig 5 (analytic DCBA curves) stand; the text needs edits (B09, B13, B38, B42). The reported rows ran on tag-equivalent code (29 Mar–21 Apr 2026) with: CLIP term without gradient (B01), COCO/Flickr metrics in a compressed space (B02/B03), unseeded GAN-free victim (B32), non-deterministic GPU (B33), GIFD projection silently off (B36).
2. **The metric bugs change the numbers by a lot** [ran, P3]: on the same saved reconstruction the old COCO PSNR is **+6.84 dB too high** (15.16 → 8.32 dB, B02); old CIFAR SSIM is **2–4× too low** (GIFD 0.061 → 0.290, CXGIA 0.170 → 0.414, B03). The paper's COCO GIFD 19.87 dB is ≈ 13 dB in pixel space, in line with CXGIA 12.6 dB at HEAD (`captures/phase2/b38_log`).
3. **Refactor claim holds** (golden bit-identical, header). All Phase-2 fixes are pinned off in the golden presets.
4. **The paper's per-dataset tuning is not in the committed configs** [doc: workbooks]: CLIP λ CIFAR 0.01 / COCO 0.1 / Flickr 0.05 and σ COCO 7 / Flickr 3 vs committed λ 0.1 (img) / 0.01 (txt) and σ 5 everywhere. In Table VIII the COCO MMGIA baseline used λ 0.01 while CXGIA used 0.1.
5. **Victim architecture vs paper** [ran, P2]: FedCola-d6 has **two separate 6-block stacks** (image, text) sharing only the final LayerNorm; the paper says "modality-agnostic transformer blocks" (`docs/main.tex:386`). `--pretrained` loads ViT-S into the image embedding, image blocks **and the shared final LayerNorm** (so the text path is not fully random either).
6. **Top blockers:** B > 1 (B22 + per-pair loss + GT pairing; L) → X14; trained victims (no FedCola trainer, checkpoint load runs *after* the attack; L) → X15; defences on the MM path (CENSOR / Soteria cannot run on FedCola MM, no clip+noise DP, clipping is a no-op against cosine matching; M) → X16; logging of λ(t) / w_m / CLIP sim / weighted per-term losses (M) → X02, X04, X08; CWSF schedule enum with a step counter (M) → X02; prior-only switch (S) → X09; aggregation + paired-stats script (S) → all.
7. **Cheapest path to X13** (main table, B = 1, untrained): ready after the owner settles IG budget, CIFAR ids, per-dataset λ/σ and runs K1, plus an aggregation script (S). Cost on this laptop: ≈ 190 GPU-h per dataset on d6 (IG 24 + IG+MMGIA 40 + GIFD 31 + GIFD+MMGIA 47 + CXGIA 47 h; IG at 13 000 steps, before the B38 text-stop saving), ≈ 570 GPU-h for 3 datasets.
8. **Throughput** [ran, P4/P8]: per optimiser step on d6 (deterministic, laptop): IG 164 ms, IG+MMGIA 275 ms, GIFD ≈ 217 ms, CXGIA 327 ms; CXGIA d12 ≈ 471–522 ms. Full run (10 targets × 4 restarts × 13 000 steps): GIFD ≈ 31 h, CXGIA ≈ 47 h (d6). Peak memory ≤ 2.9 GB per attack. **Depth is the lever, width is not**: the victim's matching step costs ≈ 12 ms per block (d2 31 ms, d6 72 ms, d12 144 ms), while halving the width (192) saves nothing at B = 1. Replacing d12 by d2 as the second victim cuts the full plan by ≈ 31 % (≈ 3 480 → 2 400 GPU-h); running 2 attacks per GPU cuts wall time a further ≈ 27 % with identical results (§4.1). Both together ≈ 1 750 laptop-GPU-h of wall time.
9. **DCBA** is cheap to drop in code (one generator, one test file, the `targets.dcba` block, one preset); uniform `[1000]*13` is exactly the GIFD baseline at the same 13 000-step total. DCBA also reshapes each layer's lr anneal (`get_lr(step/steps[l])`), not only the step count.
10. **New findings** (proposed ledger rows B42–B50, §4.2): architecture text, pretrained shared norm, trained-victim wiring, MM defences, CLIP side rule for list / `def` subsets, per-dataset tuning, mixed code states, `colearn_param: blocks` no-op, `N/A/` data root.

## 3. Part A — change audit

### A1.1 Which code produced the paper numbers [doc + read]

| fact | evidence |
|---|---|
| Paper d6 run directories are named in `Censor-depth6.xlsx` ("Main Files", "DCBA files"): dated **29 Mar – 21 Apr 2026** (e.g. `d6_j_GAN_FC_coco_GIFD_..._Mar.29_11.55.03`, `d6_j_BG_FC_coco_GIFD_ExpGminC01_L7S7_..._Apr.21_05.49.57`) | workbook dump `captures/review/workbooks/Censor-depth6__Main_Files.csv`, `__DCBA_files.csv` |
| Attack code changed **once** in that window: `528f595` (6 Apr, the tag) — CWSF `CLIP_confidence_schedule` modes + bell decay. Before it, a truthy schedule used the **average** confidence (`:1604`); after, `global_min` is selectable | `git show 528f595`; `git log tdsc-before-refactor-v1 -- inversefed/ run_*.py FedCola/` (nothing between 17 Jan and 6 Apr except victim registry entries) |
| Every *reported* CWSF row is a "Gmin exp" run dated ≥ 7 Apr (workbook marks "<Gmin exp"); GIFD / IG / MMGIA / CWF rows do not depend on the schedule mode → **the tag is a faithful proxy for every reported row** | workbook "Main Tables" col. K |
| The server ran uncommitted code: `mome_small_patch16_depth6` (d6) was committed on 6 Apr (`8541878`), but d6 runs exist from 29 Mar | git + workbook |
| Paper-era flags: `--pretrained`, `--colearn_param none`, `--imnorm`, `--seq_len 10/20`, `mome_small_patch16_depth6` | `git show tdsc-before-refactor-v1:run-joint-coco-biggan.sh`, `run-joint-cifar.sh` |
| The run directories themselves are **not on this machine** (only Jan smoke runs in `~/mnt-disk/results/censor-fedcola`, 69 dirs, no `d6_j_*`) → old numbers cannot be re-scored here | [ran] `ls` |

### A1.2 Behaviour changes tag → HEAD

| group | change | ledger | restore with | proof |
|---|---|---|---|---|
| refactor | config tree, shared run loop, shims, run records, reconstructor split, resolvers / gates, ids from tokenizer, clean config groups | Phase 1 steps 1–7, B17 | — | golden bit-identical (header) |
| fix (pinned) | CLIP gradient to image + text | B01 | `CLIP_grad_mode: legacy` | golden |
| fix (pinned) | shared reconstruction per modality (GAN text matches the GAN image; GAN-free optimisers own one modality) | B04, B05 | `joint_shared_recon: false` | golden |
| fix (pinned) | deterministic GPU (cudnn, cuBLAS, math SDPA, matmul resize) | B33 | `deterministic: false` | `captures/phase2/b33_detcheck` |
| fix (pinned) | GIFD latent projection reaches the reconstructor (`project: true` was dropped) | B36 | `project: false` | golden |
| fix (pinned) | victim's own normalisation (COCO/Flickr 0.5/0.5) | B02 | `norm_from_victim: false` | golden; P3 |
| fix (pinned) | PSNR/SSIM/LPIPS on [0,1] | B03 | `metrics_pixel_space: false` | golden; P3 |
| fix (pinned) | unreachable word-embedding block left out of matching / C_m / Q_m | B11 | `match_reachable_only: false` | golden |
| fix (pinned) | `image_norm` divisor = H·W of the optimised image | B12 | `image_norm_from_input: false` | golden |
| fix (pinned) | early stopping (GAN-free text plateau; convergence snapshots) | B38 | `early_stop: none` | golden; `b38_cmp` |
| fix (pinned) | caption-only BLEU/ROUGE per entry; per-restart text convergence every step | B16, B40 | `text_metrics / text_convergence: legacy` | golden (`g3_golden`) |
| fix (no pin, identical on golden) | DCBA text counter cumulative; 0-step layer; CSV writer (pandas 2); recorded target ids; Flickr label order; unknown schedule names refused; B06 log line | B07, B39, B14, B35, B30, B10, B06 | — | golden; tests |
| config default (paper presets only) | `set_seed: 0` (all methods), per-side λ img 0.1 / txt 0.01, `image_norm: 0`, projection on, early-stop θ 0.975/0.995 P 50 W 1000 δ 0.01, GAN text runs its budget | B32, B37, B12, B36, B38 | `LEGACY_PINS` + `attack.clip_lambda_img=0.01 attack.clip_lambda_txt=same` + old seeds | T9 `tests/config/test_paper_presets.py` |

### A2. Bug ledger status (B01–B41 + new)

T-ids: V–VI MSGI image, VII MSGI text, VIII main, IX–XI depth, XII–XV DCBA, XVI CWSF; F1/F4/F6 figures. Effort for open rows only.

| id | present at HEAD? | changes numbers of | fix effort | blocks |
|---|---|---|---|---|
| B01 | no — fixed (`full`) [ran: tests b01a–k; `captures/phase2/b01_probe*`] | VIII (MMGIA, Proposed), IX–XVI, F1, F6 | — | — |
| B02 | no — fixed [ran P3] | every COCO/Flickr image number (V, VI, VIII–XVI, F1) | — | — |
| B03 | no — fixed [ran P3] | SSIM/LPIPS everywhere | — | — |
| B04 | no — fixed [read `src/attack/joint.py`; golden] | GAN-path rows (VIII GIFD/Proposed, IX, XI–XVI) | — | — |
| B05 | no — fixed | GAN-free rows (V–VII, VIII IG/MMGIA, X) | — | — |
| B06 | log only (by design) | none | — | — |
| B07 | no — fixed | none at paper budgets (text budget never bound) [doc] | — | — |
| B08 | **yes** [read `src/models/resolve.py`] | none in paper | S | X05/X07 on ResNet / non-16 patch victims |
| B09 | paper-text fix only | none | S (paper) | — |
| B10 | no — fixed | none (committed strings valid) | — | — |
| B11 | no — fixed; effect ≈ 0.02 % of ‖g_txt‖² [doc] | VII (tiny) | — | — |
| B12 | no — fixed; term negligible; `image_norm: 0` | none measurable | — | — |
| B13 | decided: keep pretrained, fix paper | interpretation of V/VI ("untrained", l.935) | S (paper); random-init switch M | X05 (random-init embedding variant), X15 definition |
| B14 | no — fixed | none (pandas 1.5.3 byte-identical) | — | — |
| B15 | yes (`.gitignore:2-3`) | none | S | — |
| B16 | no — fixed | none in paper (BLEU table commented out) | — | — |
| B17 | done | none | — | — |
| B18 | **yes** [ran: golden G10 crash] | image-client claim l.1116 (no table) | M | X12 (text / GAN-free `mm` path) |
| B19, B20, B25 | yes (D4 legacy, untouched) | none | — | — |
| B21 | yes, latent (`src/attack/closure.py:278` reuses `i`; with `bn_stat > 0` the CLIP terms would read caption `i` = last BN index) | none (`bn_stat` 0) | S | — |
| B22 | **yes — gated** (`batch-size-1`) | none (B = 1) | L (§4 C2) | X14 |
| B23 | yes (`defense.py:23`), but neutralised: `construct_model` re-seeds torch / cuda / numpy / random after the import (`inversefed/nn/models.py:22-27`, `inversefed/utils.py:74-81`) | none | S | — |
| B24 | **yes**: a width ≠ 384 keeps the legacy `(L, 384)` dummy + WARNING (`src/models/resolve.py:99-108`) | none (d6/d12 = 384) | S | X01/X05/X13–X15 on narrower victims |
| B26 | yes (`inversefed/nn/models.py:171`) | image-client claim | S | X12 |
| B27 | decided (`Best_first_*`) | which row the paper reported is unknown [doc] | — | — |
| B28 | yes | provenance only | M | registry (C13) |
| B29 | yes (`'None'` string in `configs/attack/base_*.yaml`) | none | S | X16 hygiene |
| B30 | no — fixed | Flickr unimodal (no table) | — | — |
| B31 | **yes** (unimodal / text floors need `add_keys`) | image-client claim | M | X12 |
| B32 | no — fixed: IG+MMGIA and CXGIA now attack identical weights (same true-gradient norm 2.5611722, loss 0.9154283, COCO id 10) [ran: `captures/phase2/{b38_cmp,g3_check}/*/table_0_epoch_input_gradient_norm.csv`] | V–VII, VIII IG/MMGIA, X; every GAN-free vs GAN comparison | — | — |
| B33 | no — fixed; cost see C14 | repeatability of all GPU tables | — | — |
| B34 | yes, unreachable configs | none | S | — |
| B35 | no — fixed | none (per-layer tables only) | — | — |
| B36 | no — fixed (owner: on) | GIFD-type rows (VIII, IX, XI–XVI, F1, F6) | — | — |
| B37 | decided; K1 confirm run pending | all CLIP rows after B01 | — | X02/X08/X13 need K1 |
| B38 | implemented (GAN-free text stops; image + GAN text run budget) | none (paper used fixed budgets); Alg. 1 θ text | — | — |
| B39 | no — fixed | none | — | — |
| B40 | no — fixed | VII (granularity 50, first restart) | — | — |
| B41 | owner (text "near-perfect" claim vs CXGIA F1 0.70, 1 target) | VIII narrative, l.948/1013 | — | X13 (check on the reruns) |
| **B42 new** | Paper: "modality-agnostic transformer blocks" (`docs/main.tex:386`, Fig. 3); code: one block stack per modality (`FedCola/src/models/mome.py:1005-1023`, `colearn_param none`), only `norm` shared [ran P2] | Fig. 3 / text | S (paper) | — |
| **B43 new** | `--pretrained` also loads ViT-S's final LayerNorm into the **shared** `norm` (mean weight 2.36 vs 1.0), i.e. the text output norm is ImageNet-pretrained (`mome.py:1076-1091`) [ran P2] | "untrained" definition | S | X15 definition |
| **B44 new** | trained-victim path not wired: `use_saved_models` loads **after** the attack (`src/pipeline/attack_run.py:960-969`), load name `model_epoch_{modality}_{e}.pt` ≠ save name `model_epoch_{e}.pt` (:1008); no FedCola FL trainer in the repo [read] | none | M (wiring) + L (trainer) | X15 |
| **B45 new** | MM defences: `orthogonal` (CENSOR) calls `model(ground_truth)` + CrossEntropy (`defense.py:173-185`), Soteria needs `model.fc` (:93) → not runnable on FedCola MM; no clip+noise DP; noise std is absolute per element; **clipping is a global rescale, so it cannot affect cosine matching** (`sim_cmpr0`) [read] | none | M | X16 |
| **B46 new** | CLIP side rule is `'img' in indices` (`src/attack/closure.py:42,356,446`): with `img_indices='def'` or a **list** subset (programmatic MSGI) the image closure gets the text-side CLIP term / λ [read] | none today (paper CLIP runs use `fedcola_*` strings) | S | X05/X07 with lists, X09/X10 "Total"+CLIP |
| **B47 new** | per-dataset tuning used in the paper (λ, σ) not in committed configs; baseline vs proposed used different λ in Table VIII (COCO) [doc: workbooks] | VIII, IX, XI | owner | X13 |
| **B48 new** | `colearn_param: blocks` is a no-op (assigns a loop variable, `mome.py:1108-1111`) [read] | none (paper uses `none`) | S | victim variants using it |
| **B49 new** | default data root is the literal `N/A/` (`configs/paths/local_wsl.yaml:10`); CIFAR lives in `./N/A/cifar-100-python` [ran `ls`] | none | S | AWS setup |
| **B50 new** | the attack never logs λ(t), w_m, C_m or CLIP sim per step (printed only when sim > `CLIP_convergence_threshold`, `closure.py:362,452`); per-term losses logged raw, unweighted, GAN-free path only, every 100 its (`src/attack/joint.py:578-579`) [read] | none | M | X02, X04, X08, R1-M7 |

| **B51 new** | the FedCola victim flags live under `model.cli.--<flag>`; Hydra's override grammar rejects `--` in a key (`LexerNoViableAltException`), so a victim (e.g. d2) cannot be chosen from the command line — only through a `configs/model/` preset [ran P4 `cxgia_390_d2.log`] | none | S (presets / key aliases) | X01, X05, any depth variant |

**Focus items (spec §3 A2).**
- **B01** [ran]: pre-fix probe (`docs/PHASE0_SURVEY.md:167`): `z_img.requires_grad=False`, `d loss/d image = None`. Phase-2 probe at λ 0.1 (`captures/phase2/b01_probe{,_v2}`): `legacy` adds **0** to the IG+MMGIA image gradient and a non-CLIP-aligned term on the GAN latent (cos 0.50/0.74 to the CLIP direction: the hidden w_m / λ(t) path); `full` adds 0.3–2.7 % to the latent gradient with cos 0.88–1.00 to the CLIP-alignment direction and 1.3–1.9 % to the text gradient. Tests b01d/e (no legacy gradient; image gradient = finite difference) pass.
- **B02 / B03** [ran P3, same saved reconstruction]: COCO legacy-norm GIFD: PSNR 15.16 (old space) → **8.32** (pixel); SSIM 0.041 → 0.057; LPIPS-VGG 0.697 → 0.698. CIFAR (B02 n/a): PSNR equal; SSIM IG 0.005 → 0.018, GIFD 0.061 → **0.290**, CXGIA 0.170 → **0.414**; LPIPS-Alex GIFD 0.675 → 0.623, CXGIA 0.611 → 0.586. Workbook IG LPIPS-Alex 1.33 (CIFAR) / 1.12 (COCO) are > 1, the signature of LPIPS on non-[−1,1] inputs. The +6.8 dB is an offset only where nothing clips (GAN images); IG's wider clamp bounds clip, so IG rows cannot be corrected by a constant.
- **B04, B05, B11** [read + doc]: B04 — CWSF's `C_img` on the text side and the text CLIP target came from the random dummy image → C_m and λ(t) on the text side were driven by noise; B05 — GAN-free text optimiser also moved the image (and vice versa), so IG/MMGIA rows had two optimisers per modality; B11 — C_txt capped < 1 but measured cap 0.9999 and min(C) = C_img in 100 % of steps (λ(t) unaffected).
- **B13** [read]: paper runs used `--pretrained` (scripts above). "Untrained" in code today = image path ViT-S/ImageNet (+ shared norm, B43), text path random (seed). A truly random victim = `--pretrained false` (exists: `configs/model/*.yaml` flag).
- **B32 / B33** [ran]: paper GAN-free rows: victim drawn from the unseeded numpy RNG (seed recorded in the old CSV `seed` column); GAN-based: seed 123 → **not the same victim**. At HEAD: same victim and same true gradient across methods (above); deterministic repeat byte-identical (`b33_detcheck`).
- **B07** [doc]: no number changed at paper budgets (txt 30000 > legacy max `index*steps` ≈ 9.7k); on the GAN path the text never gets more than Σ image steps.
- **B22** [read]: beyond the gate — `ys` is `(1, 1000)` per restart (`src/attack/gifd.py:149-154`); CLIP terms use one caption `batch_label[i]` with `i` the batch-loop index (`closure.py:309,326,374`); `cross_modal.py:73,100` `squeeze(0)`; the client loss is a **per-pair cosine embedding loss, mean-reduced** (`inversefed/data/data_processing.py:52`) — no cross-sample term, so reconstructed pairs come back in arbitrary order → metrics need matching.

### A3. Re-run impact

| paper item | valid as-is? | invalidated by | must re-run? | note |
|---|---|---|---|---|
| Table I (attack comparison) | yes | — | no | descriptive |
| Tables II–IV (notation) | text edits | B09 (ε), B38 (θ rule), B37 (per-side λ not in paper) | no | |
| Tables V–VI (MSGI image d6/d12) | no | B32, B33, B03 (SSIM ×2–4 on CIFAR), B02 (COCO/Flickr), B05; B13 / B43 interpretation | yes | add random-init embedding variant (B13 review note) |
| Table VII (MSGI text) | no | B40 (first restart, every 50 its), B32, B33, B05, B11 (tiny) | yes | |
| Fig 4 (MSGI samples, d12 CIFAR) | no | B32, B33 (PNG unaffected by B03) | yes | |
| Unrelated-pair study (V-B text) | no numbers | B01/B02/B32/B33 apply to any rerun; offset k < 5 pairs a COCO/Flickr image with its own caption [doc] | yes (+ add numbers) | runs at HEAD: §4 C9 |
| Table VIII + Fig 1 (main) | no | B01, B02, B03, B04, B05, B32, B33, B36, B37, B47 (λ differs baseline vs proposed) | yes | |
| Tables IX–XI (depth) | no | as VIII; IX uses σ 5 while VIII uses σ 7/3 [doc §6] | yes | |
| Tables XII–XV + Fig 6 (DCBA) | no | B01, B02, B03, B04, B33, B36 | yes, or drop (§5) | |
| Fig 5 (DCBA iteration curves) | yes | — | no | `gaussian_steps` analytic [ran P6] |
| Table XVI (CWSF evolution) | no | B01 (rows differed only via the hidden w_m / λ path), B04, B36, B02/B03, B33 | yes | |
| Figs 2, 3 (framework, architecture) | text check | B42 (stacks are per modality) | no | |

**Per-dataset tuning in the results workbooks** [doc: `Censor-depth6.xlsx`] vs committed configs [read]:

| value | CIFAR-100 | COCO | Flickr30k | committed (`configs/targets/*.yaml`, `configs/attack/phase2_defaults.yaml`) |
|---|---|---|---|---|
| CLIP λ (CWSF / CXGIA rows) | 0.01 | 0.1 | 0.05 | one value: img 0.1, txt 0.01 (B37) |
| CLIP λ of the MMGIA row in Table VIII | 0.01 | **0.01** (10.2989) | 0.05 | same as above |
| DCBA l_p | no DCBA in VIII ("GIFD + CWSF"); 13 in DCBA tables | 7 | 7 | `peak_layer` 13 / 7 / 7 ✔ |
| DCBA σ (Table VIII) | — | 7 (value 20.2741 = the L7S7 run; label says "sig5") | 3 | `sigma` 5 / 5 / 5 ✗ |
| schedule | exp, global_min, α 2, τ 1 | same | same | `cwsf.yaml`: global_min ✔ |

## 4. Part B — readiness per capability

| cap | status | where | what is missing | effort | risk | test |
|---|---|---|---|---|---|---|
| C1 victim zoo | partial | `FedCola/src/models/mome.py:902-1323`, `configs/model/*.yaml` | presets for d2 / tiny / other widths; B24 + B08 hard gates; block swap class | S (depth), S–M (width), M (block swap) | pretrained ViT-S only fits 384-dim / 16-patch | P2-style layout probe + golden on d6 unchanged |
| C2 batch > 1 | missing | gate `src/attack/gates.py`; sites in A2 B22 | per-image ys, per-pair CLIP, text dummy `(B, L, d)` plumbing, GT↔recon matching (Hungarian on LPIPS for images, token-F1 for text), metrics per pair | L | loss is per-pair cosine (no negatives) → pairing ambiguity is inherent | toy B = 2 run with known GT; permutation test |
| C3 trained checkpoints | missing | `src/pipeline/attack_run.py:960-1010` | FL trainer (upstream FedCola), load-before-attack, checkpoint keys in run records | L | training cost / matching FedCola's own recipe | load → same true gradient as a saved one |
| C4 budgets / early stop | exists | `src/attack/early_stop.py`; `configs/attack/*` | per-layer GIFD stop is off by owner choice (image runs budget) | — | GIFD gains come at layer ends | `tests/attack/test_early_stop.py` |
| C5 logging hooks | partial | `early_stop_<tid>.json` (`early_stop: trace`: per-step match loss + C_img/C_txt per optimiser); `joint.py:578` | λ(t), w_m, CLIP sim, weighted per-term losses, LPIPS-to-GT trajectory, wall-clock per step; GAN path logs no per-term losses (B50) | M | log volume (13k steps × 4 restarts) | one jsonl per target; golden unchanged with hook off |
| C6 CWSF schedule variants | partial | λ: `src/attack/closure.py:404-436`; w_m: `:384-399`; Q_m (MMGIA): `:237-240,336-342`; enums `src/attack/constants.py` | `cosine(t)` / warm-up→decay need the step index in the closure (not passed today); one enum `clip_schedule` | M | — | unit test per schedule λ(t) curve |
| C7 factorial toggles | partial | presets `ig`, `ig_mmgia`, `gifd`, `gifd_mmgia`, `cwf`, `cwsf`, `cxgia`; IG+CWSF via flat keys (workbook runs exist) | **prior-only** (drop image gradient matching, keep GAN/TV/CLIP) | S | text still needs matching | λ_match = 0 gives zero matching gradient |
| C8 automated MSGI | partial | `inversefed/indices_fedcola.py:3-52` (name-based), `src/attack/costs.py:18-31` (accepts a list) | enumeration script + LPIPS ranking; B46 side rule for lists | S–M | proxy↔held-out transfer | enumerate d6 subsets = expected counts |
| C9 unrelated pairs | exists [ran] | `src/pipeline/attack_run.py:565-566` | numbers + k ≥ 5 rule | S | COCO / Flickr consecutive indices share an image [doc] | P4 `unrel_*` |
| C10 unimodal image client | partial | `targets/cifar100_img.yaml`; golden G6/G7 run with `add_keys` | `coco_img` / `flickr30k_img` presets; B31 keys; B26 head size; B18 for GAN-free text | M | it is FedCola with `modalities=[img, None]` (same image path, no text stack) [read `inversefed/nn/models.py:174-175`] | golden G6/G7 |
| C11 defences | partial | `src/pipeline/attack_run.py:678-705`, `defense.py`, closure mirror `closure.py:251-262` | MM-compatible CENSOR; DP = clip then calibrated noise σ·C; strengths in config; B45 | M | clipping alone is a no-op vs cosine matching | noise σ = 0 ≡ no defence (golden) |
| C12 metrics + stats | partial | `src/pipeline/image_space.py:50-59`, `src/pipeline/text_metrics.py`, `src/attack/text_convergence.py` | aggregation (mean ± sd per method × dataset), paired tests, CLIP-sim evaluator in `scripts/` | S–M | — | aggregate golden tables |
| C13 run registry | partial | `src/pipeline/run_records.py` (`runtime_report.json`, `config.yaml`, `target_selection.json`), `early_stop_<tid>.json`, `table_Metrics*.csv` | instance/host, run id / exp id naming, model state, per-target wall-clock, a collector script | S | — | registry row per golden run |
| C14 reproducibility | exists | `set_random_seed` (torch, cuda, numpy, random; `inversefed/utils.py:74-81`), `deterministic` (`attack_run.py:208-231`) | — | — | cross-GPU determinism not guaranteed (L4 vs laptop) | `b33_detcheck` |
| C15 throughput | measured | P4 | — | — | laptop thermals | §C15 |

**C1** [ran P2, read]
- Registered victims: `mome_small_patch16_depth2|depth6`, `mome_small_patch16` (d12), `mome_tiny_patch16` (192-d, 3 heads), `_patch8`, `_patch32`, `mome_resnet{18,34,50}_small` (ResNet embedding + transformer), `mome_resnet{18,34,50}_full`, `_224_in21k`, `_base_patch16_224_ours`. Presets: only `fedcola_d6`, `fedcola_d12`, `resnet18_full`.
- d6 layout (pretrained flag irrelevant to shapes): `embeddings.0` (patch) 4 tensors 0.37 M; `embeddings.1` (text; word table 30522×384) 5 tensors 11.73 M; `blockses.0` (image) 72 tensors 10.65 M; `blockses.1` (text) 72 tensors 10.65 M; shared `norm` 2 tensors; no heads (`rtv`). Total 33.40 M. d2 19.20 M, d12 54.69 M.
- **Architecture check:** `MAIN_CONTEXT.md` is right — one stack per modality; `blockses[0] is blockses[1]` = False, no shared attention objects; only `norm` is shared (paper l.386 wrong → B42).
- `resnet18_full`: 65.69 M, keeps 12 image transformer blocks (21.3 M) that get zero gradient; `select_indices_fedcola` skips them.
- (a) depth: one registry function + preset (S). Width: registry `embed_dim/num_heads` + B24 hard gate (S); `--pretrained` only for 384-d (ViT-S) / 192-d (`mome_tiny`, ViT-Ti). (b) middle-block swap: constructor arg `block_fn` (`mome.py:921`, used for both stacks) → a new block class with the `Block` signature (MLP-Mixer / conv) + registry entry (M).
- MSGI names are name-based (`embeddings.N`, `blockses.N`) → generalise to any `ModalityAgnosticTransformer`; the shared `norm` is in no modality subset (only `def`).

**C2** [read] sites: gate; `ys (1, classes)`; one caption to CLIP; `squeeze(0)` in CLIP preprocessing; text dummy init and de-embedding loops already iterate `num_images`; per-image metrics loop exists (`attack_run.py:866-940`) but pairs by index. Pairing: none today — needs Hungarian on LPIPS (image) and on token-F1 (text); the per-pair cosine loss keeps each dummy (image_k, caption_k) pair together, so match pairs jointly. Effort L for IG, MMGIA, GIFD, CXGIA together (GIFD/CXGIA add per-image ys and per-image ILO latents).

**C3** [read + ran P5] no FedCola FL trainer (FedCola/src has models, datasets, options, utils only); the run loop's local SGD (after the attack, per-pair cosine loss, single client) is not FedCola training. Load path must move before the attack and agree on names (B44). Training throughput of the model alone (P5, synthetic batches, SGD, per-pair loss): d6 ≈ 485 pairs/s (B 32–64, ≤ 2.6 GB), d12 ≈ 250 pairs/s (≤ 5.0 GB) → one epoch of COCO train (413 915 pairs, `coco_train_ids.npy`) ≈ 14 min (d6) / 28 min (d12) of compute; Flickr train.csv (50 000 rows) and CIFAR-100 (50 000) ≈ 2 / 4 min. Data loading and FL simulation overhead not included. So **checkpoints are cheap to produce; the cost is the trainer code, not GPU time**. Partial / converged checkpoints per dataset × depth: L (port upstream trainer) — owner may accept "centrally trained for N epochs with the per-pair loss" as a proxy (S–M).

**C4** [read + doc] budgets: IG `attack.budget.*` mandatory (`???`; 8000 used before); GIFD `dcba total 13000` (`[1000]*13`); `txt_max_iterations 30000` (GAN path: text capped at Σ image steps); `restarts 4`; MSGI 5000 / 1000. Hook: `src/attack/early_stop.py` on both paths; GAN path per-layer windows. `Best_first_l` = best layer stage 0..l by gradient score → stopping later layers early never changes `Best_first_l` for earlier l; a rule "stop the search when the last k layers did not improve the score" fits there.

**C5** [read] available per step: total rec loss (GAN-free, every 100 its, raw prior values), `early_stop: trace` json (match loss, C_img, C_txt per optimiser, per step). Missing: λ(t), w_m, CLIP sim (logged only above θ), weighted terms, LPIPS trajectory (intermediate images saved every 2000 its, `save_intermediate_at_img`) → cheap hook = a per-step dict filled inside the closure (it already computes every quantity) and flushed by the joint loops next to the B38 trace.

**C6** [read] one enum is feasible: none (λ 0), constant (`CLIP_confidence_schedule: false`), exp-confidence (exists), MMGIA quality (`CLIP_fused_loss` — a different term, keep as its own preset), cosine(t) and warm-up→decay (need `t` and the total budget in the closure). B10 is fixed (no silent fallback). A warm-up gate on `C_min` is meaningful: B11 fixed, and min(C) = C_img in every step of the measured run [doc], so in practice the gate is on C_img (θ_img 0.975 fired at step 5703 in CXGIA, `b38_log`).

**C7** [read] IG / IG+CLIP / GIFD / GIFD+CLIP ± CWSF all exist as presets or flat keys. Prior-only: missing — a weight on the image closure's `reconstruction_costs` term (0 = off) with TV / patch / GAN / CLIP kept; the CLIP image target is already the recovered text (detached) on the shared path (B04 fix).

**C8** [read] subsets can be enumerated programmatically (`get_param_indices_fedcola` per victim; `reconstruction_costs` takes a list), but a list breaks the CLIP side rule (B46). A probe + LPIPS ranking script on top of `run_attack.py` is S once B46 is fixed.

**C9** [ran P4, P7] works at HEAD on all three datasets (`unrel_{coco,flickr,cifar}`, IG+MMGIA, 100 steps, offset 5, exit 0): image of id 10 + caption of id 15 (COCO: "a kitchen is shown with …" on the bicycle image; Flickr: "two dogs try to get the … frisbee"; CIFAR: "a lion in the image"). Test items come in blocks of 5 captions per image, so k = 1–4 pairs a target with its own image's caption (10/10 targets) and k = 5 with another image (10/10) (P7). Gap: `target_selection.json` records only the image id, not the caption id (C13).

**C10** [read + ran golden] `FedCola_IMG` = same victim with `modalities=[img, None]`, `tasks=['cls', None]`, head 25499 classes (B26). Golden G6 (GAN-free) / G7 (BigGAN) run only with explicit `add_keys` (B31); `coco_img` / `flickr30k_img` presets do not exist.

**C11** [read] noise / clipping / compression act on the full gradient list (both modalities, incl. zero-filled unused params) before `reconstruct`; the closure mirrors clipping / compression on the dummy gradient (adaptive attacker). Strength = absolute noise std per element / clip bound / prune percentage. CENSOR = `orthogonal`: `our_num_tries` × victim forward per target, but crashes on the MM input (B45). B23: neutralised by the re-seed in `construct_model`; B29: `'None'` string skips the `is None` branch but no defence branch matches → no defence (harmless, log line missing).

**C12** [read + ran] after B02/B03 every image metric is on [0,1]; LPIPS VGG and Alex both computed (`lpips.LPIPS(net=..)`, `attack_run.py:768-769`). Text: exact match, length/perfect steps (B40), caption BLEU/ROUGE (B16). No aggregation or paired-test script in `scripts/`.

**C13** [read] fillable now: run dir, git commit/dirty, start/end, wall, seeds, device, peak GPU memory (`cuda_max_memory_allocated_bytes`), argv, resolved config (arch, dataset, attack, B, defence, strength), sample ids, stop iterations (`early_stop_<tid>.json`), metrics. Missing: instance/host name, run/exp id naming, model state field, per-target wall-clock, a collector.

**C14** [read + ran] one seed drives torch/cuda/numpy/random (`set_random_seed`); same victim and targets across methods (B32 check above; T9); determinism cost: **+21 % per step** (CXGIA d6 327 vs 270 ms; whole short run 158 vs 136 s, P4 `cxgia_390{,_nodet}`).

**C15** [ran P4, P8] COCO id 10, 1 restart, `early_stop=none`, deterministic, laptop GPU. Per step = one image + one text optimiser step, from two budgets of the same attack (setup cancels); GIFD and d12 use the CXGIA setup (30 s), so ±10 %.

| attack (victim) | runs | per step | setup | full run (10 tgt × 4 restarts × 13 000) | peak GPU mem |
|---|---|---|---|---|---|
| IG (d6) | 400 / 1200 steps: 106 / 237 s | **164 ms** | 40 s | 24 h (8000 steps: 15 h) | 0.85 GB |
| IG+MMGIA (d6) | 400 / 1200: 160 / 380 s | **275 ms** | 50 s | 40 h (8000: 24 h); −32 % with the B38 text stop [doc `b38_cmp`] | — |
| GIFD (d6) | 390: 115 s | ≈ 217 ms | (30 s) | ≈ 31 h | 1.74 GB |
| CXGIA (d6) | 130 / 390: 73 / 158 s | **327 ms** | 30 s | 47 h | 2.44 GB |
| CXGIA (d6), `deterministic=false` | 390: 136 s | ≈ 270 ms | (30 s) | 39 h | — |
| CXGIA (d12) | 390: 234 s | ≈ 471–522 ms | (30–45 s) | 68–75 h | 2.95 GB |

- Earlier full-budget runs were slower per step (CXGIA 434 ms, IG+MMGIA 465 ms; `captures/phase2/b38_log`); those two runs overlapped in time (both started 2026-12-08 01:03:54, `runtime_report.json`; see the concurrency row of §4.1), so the single-process numbers above are the clean ones.
- Victim matching evaluation alone (P8, random init, B = 1): d2 31 ms, d4 50 ms, d6 72 ms, d12 144 ms (384-d); 192-d: 30 / 56 / 84 / 156 ms. BigGAN-deep-256 fwd+bwd 77 ms, CLIP ViT-B/32 image fwd+bwd 23 ms. Parameter counts of the built variants equal the registry (d2 19.20 M, d6 33.40 M, d12 54.69 M).
- d12 and B = 8 fit in 12 GB: attacks peak ≤ 2.95 GB at B = 1; the victim matching step grows 0.27 → 0.86 GB (d6) / 0.49 → 1.63 GB (d12) from B 1 → 8 (P4 `mem.txt`; that file's BigGAN figures are inflated by cuDNN workspace and not used).
- L4 (AWS): not measured — time the first run there (EXPERIMENTS §2).

### 4.1 Time reduction for the deadline (depth and other levers)

Model [ran P4 + P8]: step cost = rest + k × victim matching evaluation, k = 2 (one image + one text closure per step; predicts the measured CXGIA d12 run within ≈ 9 %) to 2.7 (fit through the measured CXGIA d6 and d12 points). Estimates, not measured attack runs (no `fedcola_d2` preset: the run could not be started, P4 `cxgia_390_d2`).

| per step (ms) | d2 | d4 | d6 (measured) | d12 |
|---|---|---|---|---|
| IG | ≈ 82 (−50 %) | ≈ 121 (−26 %) | 164 | ≈ 308 (+88 %) |
| IG+MMGIA | ≈ 193 (−30 %) | ≈ 232 (−16 %) | 275 | ≈ 419 (+52 %) |
| GIFD | ≈ 106–135 (−38…−51 %) | ≈ 159–174 (−20…−27 %) | 217 | ≈ 361–412 (+66…+90 %) |
| CXGIA / CLIP GAN variants | ≈ 216–245 (−25…−34 %) | ≈ 269–284 (−13…−18 %) | 327 | 471–522 (measured, +44…+60 %) |
| width 192 instead of 384 | no gain (P8: same or slower at B = 1) | | | |

Whole plan (EXPERIMENTS §5 run list, measured per-step costs, deterministic, laptop, IG at 13 000 steps, no early-stop saving): **≈ 3 480 GPU-h** (d6 part ≈ 1 570, d12 part ≈ 1 910).

| lever | saving vs ≈ 3 480 GPU-h | cost to the paper | status |
|---|---|---|---|
| second victim d2 instead of d12 | ≈ −1 080 GPU-h (−31 %) → ≈ 2 400 | depth claim becomes "shallower vs d6" (d2 / d6 instead of d6 / d12); needs a `fedcola_d2` preset (S) | ready after preset |
| second victim d4 instead of d12 | ≈ −890 GPU-h (−26 %) | same; d4 needs a registry entry + preset (S) | needs impl S |
| primary victim d2 instead of d6 (keep d12) | ≈ −510 GPU-h (−15 %) | the main table moves to a toy-sized victim; weaker | not recommended |
| run 2 attacks concurrently on one GPU | **≈ −27 % wall** at full budget (steady state 1.37× throughput: per step 327 → 477 ms per process with 2 processes; 3 processes 718 ms → no further gain); P9 | none: all 5 concurrent runs gave bit-identical metrics to the single run (deterministic) | ready (just launch 2 per GPU; ≤ 3 GB each) |
| `deterministic: false` | −17 % wall | loses exact repeats (B33) | ready (flag) |
| restarts 4 → 2 | −50 % | weaker best-of-restarts; changes every table | ready (flag) |
| B38 text stop on IG-type (already on) | −32 % on IG / IG+MMGIA runs (≈ −110 GPU-h) | none measured (1 target) | on |
| drop DCBA σ ablation / all DCBA | ≈ −620 / −1 550 GPU-h at measured costs (R3 = U15: 4 d6 + 6 d12 CXGIA runs; R4 = U14 + U15 − 2 added CWSF d12 runs) | §5 | owner |
| shorter fixed budgets (R2) | linear in the cut | needs convergence curves | needs C5 |

## 5. DCBA facts

- Code paths [read]: generator `src/config/dcba.py` (`gaussian_steps`, `uniform_steps`, `resolve_steps`); adapter `src/config/legacy.py` (`dcba` → `steps`); per-dataset calibration `configs/targets/*.yaml: dcba`; preset `configs/attack/cxgia.yaml` (gaussian, total 13000); floors `dcba: {mode: uniform, total: 13000}`; consumer `invert_biggan` (`src/attack/joint.py`): per-layer step loop, per-layer lr anneal `get_lr(step/steps[l])` (`src/attack/gifd.py:386`), text budget = Σ earlier steps (B07), B38 per-layer windows.
- Uniform = GIFD [ran P6]: `uniform_steps(13000) = [1000]*13`, sum 13000 — the GIFD baseline at equal total. Gaussian totals 12997–13002 (rounding); l_p 1/13 with σ 3 give the far layers **1 step** (`[3052, …, 1]`).
- Removal: keys `dcba.mode|peak_layer|sigma` (keep `dcba.total` / uniform as the budget knob), `targets.dcba`, `attack/cxgia.yaml` → `cxgia = cwsf`; tests `tests/config/test_dcba.py` (T1, regenerates the 15 committed lists — keep while floors exist), `test_paper_presets.py` / `test_validate.py` references; golden presets G1/G2/G4/G7/G9 use `dcba: uniform` only → unaffected.
- Dependencies: CWSF λ(t) depends on confidence only, not on layer timing; but DCBA changes (i) each layer's lr anneal length, (ii) how many text steps run while each image layer is active, (iii) B38's per-layer plateau windows. Nothing else reads `peak_layer` / `sigma`.

## 6. Part C — readiness per planned experiment

Per run = 1 attack × 1 dataset × 1 victim × 10 targets × 4 restarts, this laptop GPU, deterministic, from the measured per-step cost (C15) × 13 000 steps (IG budget assumed 13 000) × 4 restarts × 10 targets; d12 runs ≈ 1.5×, d2 ≈ 0.6–0.75× (§4.1).

| X-id | experiment | needs caps | status | blockers | est. wall-clock per run |
|---|---|---|---|---|---|
| X00 | regression: 2–3 old d6 numbers after fixes | C12, C14 | ready (with `LEGACY_PINS`; old run dirs not here → compare to workbook values) | old seeds unknown for GAN-free (B32) | ≈ 9 h per GIFD-type cell on 2 targets (full budget); 2–3 cells ≈ 1 day |
| X01 | timing + convergence calibration per attack × arch | C4, C5, C15 | ready after fix B50 (λ/CLIP logging) for d6/d12; needs impl C1 for new archs | B24, B08 for new widths; new presets (Hydra cannot override `model.cli.--model_name`, P4 `cxgia_390_d2`) | short runs ≈ 2–4 min each (P4 style); 1 full-budget target per attack × arch ≈ 2–8 h |
| X02 | CWSF schedule ablation (6 variants) | C6, C5 | needs impl C6 enum (+ step index) and C5 | B50 | 31–47 h (GIFD / CLIP variant, d6) × 6 |
| X03 | DCBA uniform vs Gaussian (optional) | — | ready | — | 31–47 h (GIFD / CLIP variant, d6) × 2 |
| X04 | generic-pull diagnostic (CLIP sim vs LPIPS trajectory) | C5 | needs impl C5 (CLIP sim per step; LPIPS offline from saved intermediates every N) | B50 | +5–10 % per run (logging) |
| X05 | image MSGI probes (subsets × archs × proxy sets) | C8, C1 | needs impl C8 script + C1 variants | B46 (lists), B24/B08 | ≈ 1.5 min per (subset, target) at 500 steps, 1 restart (IG-type, 40 s setup; setup shared if looped in one process) |
| X06 | text MSGI (iterations to length/perfect) | C1 | ready (B40 per-step record) | — | ≤ 9 h (d6) / ≤ 17 h (d12) per subset pair (5000 / 1000 steps) |
| X07 | MSGI transfer (proxy → held-out) | C8 | needs impl C8 | B46 | as X05 |
| X08 | sensitivity sweep (weights, α, τ; σ/l_p if DCBA kept) | C5 | ready for single knobs (flat keys); needs C5 for magnitudes | B50 | short runs ≈ 15 min (CXGIA, 2 targets × 1300 steps) / 7 min (IG+MMGIA) each [doc §3.0] |
| X09 | factorial image-grad × GAN × CLIP incl. prior-only | C7 | needs impl prior-only (S) | B46 if `def` subset | 31–47 h (GIFD / CLIP variant, d6) / 24–40 h (IG / IG+CLIP, 13 000 steps, d6) per cell |
| X10 | leave-one-out (MSGI/CLIP/CWSF/DCBA/TV/patch) | C7 | ready (flat keys) | B46 for MSGI = `def` + CLIP | 31–47 h (GIFD / CLIP variant, d6) per cell |
| X11 | unrelated-pair study | C9 | ready (ran at HEAD on 3 datasets; k = 5) | k ≥ 5 (owner) | 31–47 h (GIFD / CLIP variant, d6) |
| X12 | unimodal image vs multimodal (optional) | C10 | needs impl presets | B31, B26, B18 | 24–40 h (IG / IG+CLIP, 13 000 steps, d6) / 31–47 h (GIFD / CLIP variant, d6) |
| X13 | main table B = 1 untrained (IG, MMGIA, GIFD, GIFD+MMGIA, CXGIA) | C12, C14 | ready after owner decisions (IG budget, CIFAR ids, λ/σ per dataset B47, K1) + aggregation script | B47, B41 check | ≈ 190 GPU-h per dataset (5 attacks, d6); ≈ 570 GPU-h for 3 datasets |
| X14 | batch B = 4, 8 | C2 | blocked | B22 (L) | memory fits (est. ≤ 5.5 GB CXGIA d12 at B = 8, P4 `mem.txt`); step cost unmeasurable until built (victim step memory 0.27 → 0.86 GB at B 1 → 8) |
| X15 | trained victims (partial, converged), B = 1 | C3 | blocked | B44 (+ trainer, L), B43 definition | as X13 + training |
| X16 | defence sweep (Censor ×3, DP ×3) | C11 | needs impl (MM CENSOR, DP clip+noise) | B45 | 31–47 h (GIFD / CLIP variant, d6) per cell |

## 7. Proposed implementation order

1. Owner decisions §8 (λ/σ per dataset, IG budget, CIFAR ids, B > 1 pairing, "untrained", DCBA, defences) — unblocks X13 config. 0 effort.
2. Aggregation + paired-stats script + run-registry collector (C12, C13) — S — all X.
3. K1 confirm run (owner OK, ≈ 25 min) — X13, X02, X08.
4. Per-step logging hook: λ(t), w_m, C_m, CLIP sim, weighted per-term losses, both paths (B50, C5) — M — X01, X02, X04, X08.
5. B46 CLIP side rule from the closure's modality, not the subset string — S — X05, X07, X09, X10.
6. Prior-only switch (image match weight) — S — X09, X10.
7. CWSF schedule enum with step index (C6) — M — X02.
8. Victim presets: `fedcola_d2` first (S; the biggest time saving, §4.1, and B51), then d4 / block swap via `block_fn`; B24 / B08 hard gates only if widths or patch sizes change — S–M — X01, X05, X07, X13 (≥ 2 archs).
9. MSGI probe enumeration + LPIPS ranking script (C8) — S–M — X05, X07.
10. Unimodal image presets + B31 / B26 (C10) — M — X12.
11. MM defences: DP clip+calibrated noise; CENSOR on the FedCola MM loss (B45; D4 means a new module, not editing `defense.py`) — M — X16.
12. Trained victims: trainer port or proxy, load-before-attack, model-state record (B44, C3) — L — X15.
13. Batch > 1: per-image ys / CLIP / pairing metrics (B22, C2) — L — X14.

## 8. Owner decisions

| decision | options | recommendation | consequence |
|---|---|---|---|
| B47 per-dataset λ / σ | (a) one λ / σ for all datasets (committed); (b) per-dataset values from the workbook, set on dev ids | (a) for the reruns, report the tuning record; (b) only if tuned on dev ids for every method incl. baselines | (b) needs `targets`-level λ keys and a tuning budget |
| B01 / B37 CLIP mode + λ | `full` img 0.1 / txt 0.01 (decided) vs `image` mode | keep; run K1 first. P4's IG+MMGIA run (λ img 0.1 / txt 0.01) logged CLIP sim > 0.5 from early on (0.68 at step 400) while the caption was 9/10 tokens right (true pairs sit at 0.25–0.37): the image side alone inflates CLIP sim, so K1 must report CLIP sim(recon image, true image), not sim(image, caption) | if K1 shows co-adaptation, fall back to `image` |
| B04 / B05 / B11 | fixed, on | keep | none |
| B13 / B43 "untrained" | (a) pretrained image path (paper runs); (b) fully random (`--pretrained false`) | (a) for the main table + say so; (b) as an extra column / MSGI variant | (b) doubles X05 / X13 victims |
| B32 seed | 0 (decided); seeds {1, 2} for variance | keep 0; add seeds for X13 if budget allows | +2× runs |
| B33 determinism | on (decided) | keep for the paper runs; cost +21 % per step (P4). Off is a valid deadline lever only if exact repeats are not needed | same-box repeatability only |
| `image_norm` | 0 for all (decided) | keep | none |
| IG budget | 8000 (old) vs 13000 (= GIFD, l.318 fairness) | 13000 with B38 text stop | IG rows ×1.6 image steps |
| CIFAR target ids | 10..19 vs 10, 20, …, 100 | 10, 20, …, 100 (same rule as COCO/Flickr) | CIFAR old ids not comparable anyway |
| B > 1 pairing | Hungarian on LPIPS (images) + joint pair matching vs known pairing | Hungarian on image LPIPS, carry the paired caption | defines X14 metrics |
| cheapest victim variants | d2 (registered), d4 (new entry), `mome_tiny` (192-d) | **d2 as the second victim instead of d12** (−31 % of the plan, §4.1); skip narrower widths — 192-d saves no time at B = 1 (P8) and needs the B24 fix | the depth tables become d2 vs d6 |
| DCBA | keep with defaults / drop | decide with the GPU budget (§5: drop is S) | ≈ 620–1 550 GPU-h at the measured costs (§4.1) |
| defences | CENSOR adapted to MM + DP clip+noise vs noise only | DP (clip → noise σ·C) first; CENSOR only if adapted in a new module (D4) | X16 scope |
| B41 text claim | keep "near-perfect" vs soften | check on X13 reruns (per-entry BLEU / B40 records) | paper text |
| B42 architecture text | fix l.386 / Fig. 3 | fix | paper text |
| unrelated-pair k | k ≥ 5 on COCO/Flickr | k = 5: measured, pairs each of the 10 targets with another image's caption (P7); k = 1–4 pairs it with its own image | X11 config |

## 9. Probe log

| id | command | output | finding |
|---|---|---|---|
| P0 | `captures/review/scripts/p0_tests_golden.sh` (pytest; `capture_golden.py --via run_attack`; verify vs `golden/` and `captures/phase2/g3_golden`) | `captures/review/p0_pytest.txt`, `golden_head/`, `golden_head.vs_{golden,g3}.txt` | 428 passed / 14 skipped; golden bit-identical apart from bookkeeping (header) |
| P1 | `p1_workbooks.py` (stdlib xlsx reader) on `~/Downloads/Censor-depth{6,2}.xlsx`, `censor-fedcola-analysis.xlsb.xlsx`, `latex-tables.xlsx` | `captures/review/workbooks/*.csv` | run dirs and dates behind the paper tables; per-dataset λ / σ (A3) |
| P2 | `p2_arch.py <cli_args.json>` (CPU) | `captures/review/p2_arch.txt` | per-modality stacks, shared norm only; pretrained loads the shared norm; subset counts |
| P3 | `p3_metric_spaces.py` on `outputs/*_cifar100_*Dec.03*` and `captures/phase2/b0203_tiny/{legacy_norm,new}` (CPU) | `captures/review/p3_metric_spaces.txt` | COCO PSNR −6.84 dB in pixel space; CIFAR SSIM ×2–4 |
| P4 | `p4_timing.sh` (GPU; COCO id 10, 1 restart, `early_stop=none`; ig ×2 and ig_mmgia ×2 budgets, gifd, cxgia ×2 budgets, cxgia non-det, cxgia d12, cxgia d2 (refused, B51); unrelated-pair smoke ×3 datasets; `p4_mem.py`). First pass stopped by the owner after 2 runs; resumed the same day (`ig_mmgia_1200/` holds one killed partial run dir) | `captures/review/p4_timing/` | §C15, C9 |
| P5 | `p5_train_bench.py` (GPU, synthetic batches) | `captures/review/p5_train_bench.txt` | d6 ≈ 485, d12 ≈ 250 pairs/s (C3) |
| P6 | `p6_dcba.py` (CPU) | `captures/review/p6_dcba.txt` | uniform = `[1000]*13`; Gaussian sums 12997–13002 |
| P8 | `p8_victim_bench.py` (GPU; depth 2/4/6/12 × width 384/192 built from `ModalityAgnosticTransformer`, B = 1, determinism as the attack) | `captures/review/p8_victim_bench.txt` | matching eval ≈ 12 ms per block; width 192 no faster; BigGAN 77 ms, CLIP 23 ms |
| P9 | `p9_concurrency.sh` (GPU; 2 and 3 concurrent CXGIA d6 390-step runs) | `captures/review/p9_concurrency/` | single 158 s; 2 concurrent 215/216 s; 3 concurrent 296–310 s; identical `table_Metrics.csv` in all |
| P10 | `p10_counts.py` (CPU) | stdout | COCO train pairs 413 915; Flickr `train.csv` 50 000 rows |
| P7 | `p7_pairs.py data` (CPU; COCO `coco_test_ids.npy` + `captions_val2014.json`, Flickr `test.csv`) | `captures/review/p7_pairs.txt` | test items come in blocks of 5 captions per image; targets 10..100 are 10 distinct images; offset k = 1–4 pairs every target with its own image's caption, k ≥ 5 with another image (10/10) |

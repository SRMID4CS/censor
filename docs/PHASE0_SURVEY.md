# PHASE0_SURVEY — repo survey, suspected-bug ledger and hardcoded-value inventory

Status: **REPORT v0.2 (2026-11-26)** · Phase 0a of `docs/REPO_PRACTICES_TRANSFER.md` · no source code changed.
Owner decisions (2026-11-26): D1 no real COCO/Flickr data → synthetic layout fixtures; D2 reported row =
`Best_first_*`; D3 hydra-core/omegaconf installed; D4 untouched code stays untouched (noted only, not moved
or removed); D5 work on `vm-alpha-FedCola`, baseline tag `tdsc-before-refactor-v1`. The live ledger is the
table in `ROADMAP.md`; this file keeps the evidence.
Environment for every command below: WSL Ubuntu, `censor` conda env (`~/miniconda3/envs/censor/bin/python`),
repo at `/mnt/d/repos/censor`.

This is the Phase-0a survey (§1.1 of the transfer doc): what the code does today, every suspected bug
with file:line evidence (**ledgered, not fixed**), every hardcoded fact that must become config-level or
auto-inferred, and the decisions the owner has to make before Phase 0b (docs skeleton) and 0c (golden
baseline) start. Probes used for the measurements are listed in §11; they are throwaway, read-only
scripts and live outside the repo.

---

## 1. What the repo is

A fork of CENSOR (NDSS'25, gradient-inversion *defence* code built on `inversefed`/GIFD) that has been
extended into the attack code for the paper in `docs/main.tex`: **CXGIA**, a multimodal gradient-inversion
attack against FedCola (`mome_*` modality-agnostic transformer, ViT-S/16 image path + BERT-style text
embedding, contrastive image–text loss). The attack reconstructs an (image, caption) pair from one
client's gradient (batch size 1) using: GAN-free IG-style matching, GIFD (BigGAN-deep-256 + intermediate
layer optimisation), MSGI (per-modality gradient subsets), the MMGIA quality-weighted CLIP fusion, and the
paper's two additions, CWSF (confidence-weighted scheduling/fusion) and DCBA (Gaussian per-layer step
budget).

## 2. Entry points

| Script | Reconstructor | Used for | State |
|---|---|---|---|
| `run_joint_mm_rec.py` | `MultimodalJointGradientReconstructor` (`optim: joint`), falls back to `GradientReconstructor` | Paper's multimodal runs: IG, MMGIA, GIFD(+MMGIA), CXGIA, ResNet ablations | Works on CIFAR locally (prior runs in `~/mnt-disk/results/censor-fedcola`) |
| `run_mm_rec.py` | `GradientReconstructor` | Unimodal image/text clients, older MM path | 95% copy of the joint script (`diff` = the `joint` branch + `allow_unused`); **text and GAN-free IMG_TXT paths crash** (B18) |
| `run_rec.py` | `GradientReconstructor` | Original CENSOR (ResNet18 / ImageNet / FFHQ) | Not used by the paper |
| `run-*.sh` (31) | — | One shell wrapper per (dataset, modality, method, victim) | Hardcode `/home/ubuntu/mnt-disk/repos/censor/data/` and pass ~45 FedCola CLI flags |

The `.sh` files are the only place that fixes the victim (`--model_name`), text length (`--seq_len`),
pretrained weights (`--pretrained`) and normalisation (`--imnorm`). The YAML file fixes the attack. **Two
sources of truth for one run.**

## 3. Configuration system

- **Two parallel systems.** `argparse` (`inversefed/options.py` + `FedCola/src/fedcola_options.py`, ~90
  flags) and a flat YAML per run (`configs_*.yml`, 24 files, ~95 keys), read with `yaml.load` and copied
  key-by-key into a dict `config_m` that is written out **three times** (`run_joint_mm_rec.py:264-422`, one
  copy per `optim`), then merged with `DEFAULT_CONFIG` (`reconstruction_algorithms.py:51-128`). Missing keys
  silently take `DEFAULT_CONFIG` values; `_validate_config` mutates the caller's dict.
- **Off switches are sentinels, not booleans.** `CLIP_loss: -1`, `total_variation: -1`, `defense_method: None`
  (string `'None'`? — YAML parses `None` as the string `"None"`; the code tests `is None`, see B29).
- **Runtime mutation of config.** `reconstruct()` overwrites `cost_fn`, `optim`, `KLD`, `image_norm`,
  `group_lazy`, `total_variation` depending on the algorithm flags (`reconstruction_algorithms.py:525-565,
  1956-1969`). The saved config is not the effective config.
- **Dead/ignored knobs** (measured by grep): FedCola `--seed` (never read), `--patch_size` (overwritten,
  `run_joint_mm_rec.py:193-201`), `img_lr` in the GAN-based path (B06), `img_convergence_threshold`,
  `txt_convergence_threshold`, `CLIP_convergence_threshold` (log-only), `lr_same_pace` for BigGAN,
  `project` (read only for GIFD), `our_num_tries` unless `orthogonal` defence, most of the ~45 FedCola
  training flags (training is skipped: `skip_model_training: True` everywhere).

**Config → consumer map (grouped).**

| Group | Keys | Consumer |
|---|---|---|
| Algorithm switch | `optim`, `img_recon_method`, `txt_recon_method`, `geiping`, `yin`, `gifd`, `gias`, `ggl` | `run_*_rec.py` (builds `config_m`), `reconstruct()` dispatch |
| Victim | `model` (`FedCola_IMG` / `_TXT` / `_IMG_TXT`), CLI `--model_name`, `--pretrained`, `--seq_len`, `--dropout` | `inversefed/nn/models.py:169-179`, `FedCola/src/models/mome.py` builders |
| Gradient subset (MSGI) | `indices`, `img_indices`, `txt_indices` | `reconstruction_costs` (`:2687-2733`), `select_indices_fedcola` |
| Objective | `cost_fn` (`sim_cmpr0` everywhere = cosine), `weights` | `reconstruction_costs` |
| Image priors | `total_variation`, `patch_prior`, `image_norm`, `bn_stat`, `group_lazy`, `KLD`, `z_norm` | `_gradient_closure` |
| Cross-modal | `CLIP_loss`, `CLIP_fused_loss`, `CLIP_confidence_loss`, `CLIP_confidence_schedule`, `CLIP_confidence_alpha`, `CLIP_conf_shed_decay`, `CLIP_confidence_bell_k`, `CLIP_confidence_temp` | `_gradient_closure` (`:1532-1668`) |
| GIFD / DCBA | `generative_model`, `gen_dataset`, `steps` (13-list), `lr_io` (13-list), `start_layer`, `end_layer`, `max_radius_*` (13-lists), `do_project_*`, `init_ys` | `invert_biggan`, `joint_inter_optimizer` |
| Budget | `max_iterations`, `img_max_iterations`, `txt_max_iterations`, `restarts`, `lr`, `img_lr`, `txt_lr` | reconstructors |
| Targets | `dataset`, `data_path`, `num_exp`, `num_images`, `target_id`, `target_id_increment`, `unrelated_target_offset` | entry script target loop |
| Output | `exp_name`, `output_dir`, `save_intermediate_at_img/_txt` | entry script, reconstructors |
| Defence (CENSOR legacy) | `defense_method`, `defense_setting.*`, `our_num_tries` | entry script + closure |
| FL training (unused) | `train_epochs`, `skip_model_training`, `use_saved_models`, `model_load_dir`, `save_model` | entry script |

## 4. Victim models

- Built through `timm.create_model(args.model_name, ...)` after a **side-effect import**
  (`import FedCola.src.models.mome` registers the `mome_*` names; without it `create_model` raises
  `Unknown model`). `construct_model` (`inversefed/nn/models.py:169-179`) picks modalities/tasks from the
  YAML `model` string.
- Registered FedCola victims: `mome_small_patch16` (= **FedCola-d12**), `mome_small_patch16_depth6`
  (= **FedCola-d6**), `_depth2`, `mome_tiny_patch16`, `mome_small_patch8/32`, `mome_base_patch16_224_ours`,
  `mome_toy_patch16_224`, and 7 ResNet hybrids/full (`mome_resnet{18,34,50}_{small,full}`,
  `mome_resnet18_small_nopos`). Each builder repeats the same 15-line `ModalityAgnosticTransformer(...)`
  call with literal `embed_dim/depth/num_heads/img_size/patch_size`.
- Parameter layout (measured, d6, IMG_TXT): `img_embedding` 4 tensors (`embeddings.0.*`),
  `txt_embedding` 5 (`embeddings.1.text_embeddings.*`), `img_blocks` 72, `txt_blocks` 72, `heads` 0,
  **shared final `norm.weight/bias` in no group** (so never part of any MSGI subset).
  `named_parameters()` order is the gradient currency; groups are found by substring
  (`indices_fedcola.py:20-31`).
- `--pretrained` (passed by every ViT script) loads ImageNet ViT-S/16 into the image embedding, image
  blocks 0..depth-1 and the **shared** final norm (`mome.py:1063-1091`); text blocks and the BERT
  embedding module are randomly initialised. Measured: image block-0 qkv == timm pretrained (True),
  shared norm == timm norm (True). See B13.
- Text input: the dummy is fed as `inputs_embeds` (B, seq_len, embed_dim), the ground truth as token ids;
  `BertEmbeddings` adds position + token-type embeddings whose table has exactly `seq_len` rows (measured
  `[20, 384]` for `--seq_len 20`). Consequence measured in B11.

## 5. Data path

| Dataset key | Loader | Victim-input normalisation | Attack-side `dm, ds` | Consistent? |
|---|---|---|---|---|
| `CIFAR100_MM` (MM) | `_build_cifar100_mm` (`data_processing.py:257`) caption `"A {class} in the image."`, `max_length=args.seq_len` | CIFAR-100 mean/std | `consts.cifar100_mm_*` (same values) | yes |
| `CIFAR100` (img only) | `_build_cifar100` (`:228`), resize 256 → crop 224 | CIFAR-100 mean/std | `consts.cifar100_*` | yes |
| `Coco`, `Coco_img`, `Coco_txt` | `fetch_coco` + `_get_transform(args)` | **(0.5, 0.5, 0.5)/(0.5, 0.5, 0.5)** via `--imnorm` (`:171`) | `consts.coco_*` = ImageNet stats | **no — B02** |
| `Flickr30k*` | `fetch_flickr30k` + `_get_transform(args)` | **0.5/0.5** | `consts.flickr30k_*` = ImageNet stats | **no — B02** |

- Target selection: entry script takes `validloader.dataset[target_id + i*target_id_increment]`
  (`run_joint_mm_rec.py:448-470`). The **validation split** is attacked; there is no frozen target folder or
  manifest. COCO/Flickr validation ids come from `coco_test_ids.npy` / Flickr equivalent under
  `data_path`; CIFAR from torchvision `train=False`.
- `--reduce_samples` truncates the *train* id list only.
- Local machine: only CIFAR-100 is present (`./N/A/cifar-100-python`, `data_path: 'N/A'` is a **relative**
  path). COCO/Flickr are not available locally (they live under `/home/ubuntu/mnt-disk/...` on AWS).

## 6. The attack loop (joint, GAN-based image + GAN-free text = GIFD/CXGIA)

1. `g_true = autograd.grad(cos_emb_loss(model([x_i, ids], feat_out=True)), params, allow_unused=True)`;
   `None → zeros` (`run_joint_mm_rec.py:528-542`). Model in `eval()`.
2. Init per restart: `x̂_i ~ N(0,1)` (only used as the text-side dummy image), `x̂_t ~ N(0,1)` of shape
   `txt_shape`, BigGAN `z ~ N(0,1)^128`, class vector `ys ~ U(0,1)^1000` (`init_ys: optim`).
3. For each BigGAN layer `l = 0..12` with `steps[l]` iterations (DCBA list), for each restart:
   image step: `x̂_i = (G(z, softmax(ys)) + 1)/2`, normalised with `dm, ds`, closure with `img_indices`
   (+TV, patch prior, image-norm, CLIP term), Adam with lr from `get_lr(t, lr_io[l])`, spherical
   projection of `z` at layer 0, L1-ball projection of the intermediate feature for `l>0`;
   text step: closure with `txt_indices` on `(img_for_text_opt, x̂_t)` where `img_for_text_opt` is a fresh
   copy of the *random* init image, Adam at `txt_lr`.
4. After each layer: choose best restart by gradient-match score on `img_indices` (`choose_optimal`),
   record `layer{l}` and `Best_first_{l}_layer` results.
5. Metrics per result row (`run_joint_mm_rec.py:648-760`): PSNR on denormalised+clamped tensors, SSIM and
   LPIPS(vgg/alex) on **normalised** tensors (B03), feature MSE, BLEU/ROUGE for text.

Cross-modal term (`_gradient_closure`, `:1532-1668`): CLIP image/text embeddings of the current
`(x̂_i, de_embed(x̂_t))`, fused with quality weights (`CLIP_fused_loss`, MMGIA) or softmax-of-confidence
weights (`CLIP_confidence_loss`, CWSF), with `λ(t) = λ0·exp(−α·C̄)` when `CLIP_confidence_schedule` is set.
**Measured: the CLIP embeddings carry no gradient** (B01).

## 7. Outputs and RNG

**Output tree (observed in `~/mnt-disk/results/censor-fedcola/ex1_joint_biggan_..._Feb.04_01.38.54`).**
`<output_dir>/<exp_name>_num_images_<n>_defense_<d>_<Mon.DD_HH.MM.SS>/` with `main.log`,
`experiment_config_<ts>.yml` (copy of the YAML, *not* the effective config), `table_configs.csv`,
`epoch_0/{<tid>_gt.png,<tid>_gt.txt, layer0..12/, Best_first_0..12_layer/, table_Metrics.csv (one wide row per
target, ~130 columns), table_Metrics_Text.csv, table_0_epoch_*_norm.csv}`. No git hash, no resolved CLI
args, no target-selection record, no runtime report. One local CIFAR CXGIA run (1 target, 13 000 GIFD steps
× 4 restarts) took **6 h 53 min** (`main.log`).

**RNG consumption order (CPU view; GPU draws go to the CUDA generator because tensors are created with
`**setup`).** (1) `import defense` → `torch.manual_seed(123)` at import time (`defense.py:23`);
(2) `torch.manual_seed(set_seed)` (`run_joint_mm_rec.py:186`); (3) `construct_model` →
`set_random_seed(seed)` = torch `seed+1`, cuda `seed+2/3/5`, numpy `seed+4`, python `seed+6`
(`inversefed/utils.py:61-68`); (4) model init draws for every module, then `pretrain_vit` builds a *second*
full timm ViT (more draws) before copying weights; (5) per target: `_init_images` (`randn`,
restarts×1×3×224×224), `_init_text_embeds` (`randn`), `init_var` (`ys` uniform), `init_dummy_z` per restart
(`randn` 128). The order differs between GAN-based and GAN-free paths. Phase 1 must not move any of these.

## 8. Suspected-bug ledger (Phase 2 — **not fixed**)

Severity: **H** = a reported number is (or may be) wrong; **M** = wrong under a reachable config or a
fairness/interpretation issue; **L** = latent / crash in an unused path / cosmetic.

| id | sev | symptom / hypothesis | evidence | affects |
|---|---|---|---|---|
| B01 | H | **The CLIP cross-modal regulariser passes no gradient to the image or text.** `compute_clip_embeddings` and `clip_similarity` call `.detach().cpu().numpy()` and run CLIP under `no_grad`; the text goes through `de_embed_text` (argmax → string). The term therefore acts only through the fusion weights / `λ(t)`, which depend on the gradient-cosine confidence or L2 quality: in effect an extra gradient-matching term scaled by a CLIP distance treated as a constant. Plain `CLIP_loss` is a pure constant (zero effect). | `reconstruction_algorithms.py:1784-1806, 1884-1902`; probe `probe_clip.py`: `z_img.requires_grad=False`, `d loss/d image = None`, `d loss/d confidence = −0.277` | Every "+CLIP", MMGIA, CWF, CWSF row (Tables mm_table_d6, d6_vs_d12_*, fusion_additions); the ELSS/extrinsic-leakage mechanism as described in §IV-B/§IV-D |
| B02 | H | **Image normalisation mismatch on COCO/Flickr.** Victim input uses `Normalize(0.5, 0.5)`; the attack generates, clamps, denormalises and feeds CLIP with ImageNet `dm, ds`. The GAN must output a contrast-compressed image to match; GT and output are both denormalised with the wrong stats, so PSNR/MSE are computed in a compressed space. Derived (not yet measured): error scales by `(ds/0.5)² ≈ 0.21`, i.e. PSNR ≈ **+6.8 dB** relative to true pixel space for a well-matched output; clamp bounds allow values outside `[−1, 1]`. | `data_processing.py:171` (+`--imnorm` in every COCO/Flickr script), `consts.py:45-61`, `run_joint_mm_rec.py:238-244`, `reconstruction_algorithms.py:447-448, 2178`; probe `probe_model.py` V2 | All COCO and Flickr30k image numbers, saved GT images, CLIP inputs. CIFAR unaffected |
| B03 | H | **Metrics computed in mixed spaces.** PSNR on denormalised `[0,1]`; SSIM and LPIPS on victim-normalised tensors. SSIM's `C1, C2` assume data range 1; LPIPS expects `[−1, 1]` (CIFAR-normalised range ≈ `[−1.9, 2.0]`). LPIPS(alex) > 1 in the paper's IG rows is consistent with out-of-range input. | `run_joint_mm_rec.py:696-701`, `metrics.py:133-134, 153-161` | SSIM and LPIPS columns of every table (paper notes the "unusual ranges") |
| B04 | M | In the GAN-based joint path the **text-side** CLIP term and `confidence_img` are computed on `img_for_text_opt`, a copy of the *random* init image, not on the GAN reconstruction. Paper Alg. 1 fuses `z_i` of the current reconstruction. | `reconstruction_algorithms.py:2071-2073, 2139` | Text-side R_cross in GIFD+MMGIA / CXGIA rows |
| B05 | M | GAN-free joint (IG / MMGIA baselines): **both** Adam optimisers own **both** `x̂_i` and `x̂_t`, so every iteration each modality is stepped twice, by the image-subset loss at `img_lr` and the text-subset loss at `txt_lr`. | `reconstruction_algorithms.py:2397-2398, 2431-2439` | IG and IG+CLIP (MMGIA) rows; owner to confirm whether intended |
| B06 | M | `img_lr` is dead in the GAN-based path: the Adam lr is overwritten every step by `get_lr(t, lr_io[l])`. Configs show `img_lr: 0.03`; effective peak lr is `lr_io = 0.1`. | `:2085, 2107-2109` | Reporting of η_i; fairness statements |
| B07 | M | Text budget / intermediate-save iteration under DCBA uses `index * steps` (layer index × *this* layer's step count) instead of `sum(steps[:index])`. No effect while `txt_max_iterations (30 000) > Σsteps (13 000)`; wrong text cut-off and wrong log iteration numbers otherwise. | `:2041, 2138, 2149, 2195, 2299, 2309` | Any run with `txt_max_iterations < Σsteps` |
| B08 | M | `patch_size` inferred by substring of `--model_name` (`'8' in name` first); `--patch_size` ignored. `mome_resnet18_*` → 8, ResNet-34/50 → 16; the patch prior is then applied to a ResNet victim with no patches. Measured. | `run_joint_mm_rec.py:193-201`; probe V3 | ResNet ablation runs |
| B09 | L | Paper Eq. (conf-weight) adds `ε` to the denominator; code returns 0 below a 1e-10 norm threshold and clamps to `[0,1]`. | `:1832-1867` vs `main.tex:547-559` | Doc/code agreement |
| B10 | M | `global_min` (paper Eq. global-conf) is only one of four `CLIP_confidence_schedule` modes; the logged `global_confidence` is always the average; unknown modes fall back to average silently. | `:1606, 1624-1638` | CWSF runs if the mode string is mistyped |
| B11 | M | The true gradient includes `word_embeddings.weight` (GT fed as ids), the dummy path cannot (fed as `inputs_embeds` → `None` → zeros). Every subset containing `txt_embedding` or `def` includes a 30522×384 block that can never match: cosine is rescaled and **`C_txt` can never reach 1**, which shifts CWSF's `λ(t)` and the text MSGI rows. Measured. | `run_joint_mm_rec.py:539-542`, `:1458-1464`; probe V5 | CWSF schedule, MSGI text table (Total / Embedding / All-text rows) |
| B12 | M | `image_norm` is divided by `imsize_dict[dataset]²`: `CIFAR100` → 32² while images are 224×224; `CIFAR100_MM` → 224². Effective weight differs **49×** between unimodal and multimodal CIFAR runs. | `:38-46, 1510, 1514`; `configs_biggan_fedcola_cifar100_img.yml` (`image_norm 1e-6`) | Unimodal-vs-MM CIFAR comparison |
| B13 | M | **Victim image path is ImageNet-pretrained, not untrained.** Every ViT script passes `--pretrained`. Paper §V-A says "untrained network". Text path is random. Measured. | `mome.py:1063-1091, 1320-1322`; probe V4 | Paper setup statement, interpretation of d6 vs d12 |
| B14 | M | `save_to_table` uses `DataFrame.append` inside `try/except Exception`; on pandas ≥ 2.0 every call silently starts a **new** table and overwrites earlier rows. **Corrected 2026-12-09 (ledger B14): the except branch appends too, so pandas ≥ 2.0 raises at the first table; the silent loss is the catch-all replacing an unreadable table.** Local env has pandas 1.5.3 (OK); the AWS env must match. | `inversefed/utils.py:43-56` | All CSVs on a newer env |
| B15 | L | `.gitignore` lines `*.pth # ignore models`, `*.csv # ignore tables`: gitignore has no inline comments, so these never match. | `.gitignore:2-3` | Repo hygiene |
| B16 | L | BLEU/ROUGE use `recon_sentence_list` from the *last* result row only and `references=[sentence]` (breaks for `num_images>1`); `evaluate.load` is called per target (network). | `run_joint_mm_rec.py:738-794` | Text metric table |
| B17 | L | BERT `[CLS]/[SEP]` ids hardcoded as 101/102. | `utils/text_utils.py:74-76, 128-129` | Only if the tokenizer changes |
| B18 | L | `UnboundLocalError`: `init_txt` read at line 1004 before assignment at 1042 in `GradientReconstructor.reconstruct_by_latentCode` → GAN-free `FedCola_TXT` and `FedCola_IMG_TXT` through `run_mm_rec.py` crash (`run-mm-txt.sh`, `run-mm-img-txt.sh`, `run-flickr30k-txt.sh`, …). Confirmed statically and by golden run G10 (`UnboundLocalError` at `:1004`). | `:1004, 1042`; probe `probe_static.py` | Current code cannot regenerate text-only / old MM results |
| B19 | L | `FedAvgReconstructor.__init__` calls `super().__init__(model, mean_std, config, ...)` against signature `(model, device, mean_std, config, ...)` → `--accumulation > 0` path broken. | `:2528` | Unused |
| B20 | L | StyleGAN2 paths broken: base `invert_stylegan2` leaves `to_optimize` unbound for IMG_TXT; joint `invert_stylegan2` uses undefined `optim_param` and `current_step`; `stylegan2_io` hardcodes `device='cuda'`. | `:661-668, 2234, 2309, 395` | `configs_stylegan*` |
| B21 | L | `bn_stat` loop reuses `i`, shadowing the batch index used for `input_gradient[i]` and `batch_label[i]`. `bn_stat: 0` everywhere. | `:1505` | Latent |
| B22 | L | `num_images > 1` silently wrong: CLIP terms index `batch_label[i]` with the batch index, `compute_clip_embeddings` squeezes the batch, BigGAN `ys` initialised as `(1, 1000)`. Should be a hard error until supported. | `:1536, 1549, 1595, 1887, 618, 621` | Any batch > 1 |
| B23 | L | Global RNG side effect at import (`torch.manual_seed(123)` in `defense.py`). Import order changes RNG state. | `defense.py:23` | Reproducibility; keep in Phase 1, remove in Phase 2 |
| B24 | M | `txt_shape = (10, 384) if 'CIFAR' in dataset else (20, 384)`: dummy length and embed dim hardcoded, independent of `--seq_len` and `model.embed_dim`. A mismatch either crashes (longer than the position table) or silently attacks a different problem (shorter than GT). Consistent today only because the scripts pass matching `--seq_len`. | `run_joint_mm_rec.py:597-600, 634-637` | Any new dataset/victim |
| B25 | L | `Bimagenet_io_mean` typo → `imagenet_io_mean` undefined. | `consts.py:39` | `IMAGENET_IO` path |
| B26 | M | `construct_model` sets `args.num_classes = 25499 # COCO` for every FedCola victim; `nclass_dict` is ignored. Unimodal CIFAR-100 / Flickr image clients get a 25 499-way head. | `inversefed/nn/models.py:171` | Unimodal image/text client rows (head gradient, label inference) |
| B27 | M | Which result row is "the" number is undefined: per target there are 13 `layer{l}` rows and 13 `Best_first_{l}_layer` rows (best restart by image-gradient score). The paper does not say which column the tables report. | `reconstruction_algorithms.py:2018-2030`; `table_Metrics.csv` | All GIFD/CXGIA tables (owner question D2) |
| B28 | L | Mutable-default `config=DEFAULT_CONFIG` + `_validate_config` mutates in place; `reconstruct()` overwrites `cost_fn/optim/KLD/...` at runtime. The saved config is not the effective config. | `:51-137, 525-565, 1956-1969` | Provenance |
| B29 | L | YAML `defense_method : None` parses as the **string** `"None"`, not null; the code tests `is None` → the `else` branch runs every defence `if` (all false) and logs nothing. Effectively no defence, but by accident. Measured: `yaml.load` → `'None'`. | `configs_*.yml`, `run_joint_mm_rec.py:564` | Defence runs |
| B30 | L | Flickr unimodal label map is `{img: idx for idx, img in enumerate(list(set(self.images)))}`: string-set iteration order depends on `PYTHONHASHSEED`, so image→class ids change between processes. Golden captures pin `PYTHONHASHSEED=0`. | `FedCola/src/datasets/flickr30k.py` (`Flickr30kCap.__init__`) | Flickr image/text client labels and head gradient |
| B31 | M | Committed unimodal / text / older-MM YAMLs lack keys that `run_mm_rec.py` reads on their path (`KeyError: 'CLIP_loss'` for `configs_gan_free_fedcola_cifar100_img.yml`, `'skip_model_training'` after the attack for `configs_biggan_fedcola_cifar100_img.yml`, `'patch_prior'` for `configs_gan_free_fedcola_coco_txt.yml`). The configs drifted when keys were added to the scripts. Found by the first golden capture (2026-11-26). | golden G6/G7/G10 `child.log`; missing-key table from grepping `config['…']` | Unimodal-client results cannot be regenerated from the committed configs |
| B32 | H | Every GAN-free config has an empty `set_seed:` ("following Geiping et al."). `construct_model(seed=None)` then sets `model_init_seed = np.random.randint(0, 2**31-10)` from the **unseeded** global numpy RNG, so each IG / MMGIA run attacks a differently initialised victim (text blocks + BERT embedding are random-init; the image path is overwritten by pretrained weights) and initialises the attack differently. GAN-based runs use `set_seed: 123`. Measured: two captures of the same GAN-free golden run gave different `word_embeddings.weight`, different first RNG digest, different losses (first absolute difference 5.3e-3). | `inversefed/nn/models.py:22-29`; configs with empty `set_seed:`; golden G3 noise-floor diff | Pairing/fairness of GAN-free vs GAN-based rows; reproducibility of IG / MMGIA numbers |

## 9. Hardcoded facts → config-level or auto-inferred (the owner's explicit ask)

"Phase" = where the change can land: **P1** if the inferred value is provably identical to the hardcoded one
on every current config (shipped with an assertion that they agree); **P2** if inferring it changes a number.

| Fact | Hardcoded at | Single source of truth after migration | Phase |
|---|---|---|---|
| Text embed dim `384` | `run_joint_mm_rec.py:598-600, 635-637`; `run_mm_rec.py` same | `model.embed_dim` | P1 |
| Text length `10` / `20` by dataset substring | same lines | `args.seq_len`, asserted `== text position-embedding rows` | P1 (+gate) |
| Patch size by name substring | `run_joint_mm_rec.py:193-201` | `model.embeddings[0].embed.patch_size`; ResNet victims → patch prior disabled with a warning | P1 for ViT names; P2 for `resnet18` (B08) |
| BigGAN `z_dim=128`, `num_classes=1000`, 13 layers (`end_layer: 13`, 13-long `steps`, `lr_io`, `max_radius_*`) | `reconstruction_algorithms.py:399, 618-623`; every BigGAN YAML | `G.config.z_dim`, `G.config.num_classes`, `len(G.generator.layers)`; per-layer lists broadcast from a scalar or validated to that length | P1 |
| DCBA step lists (15 distinct hand-typed lists) | `configs_joint_biggan_*.yml` | `dcba: {total: 13000, peak_layer: l_p, sigma: σ}` generated by Eq. (dcba-exp). **Measured: all 15 lists regenerate with L1 difference 0** (`probe_dcba.py`) | P1 |
| Victim `embed_dim/depth/num_heads/img_size/patch_size` per builder | `mome.py:1225-1640` (17 copies) | one builder + `configs/model/<name>.yaml` | P1 |
| Image size `224`, resize `256`/crop `224` | `imsize_dict`, `resize_dict`, `centercrop_dict`, builders | `model.img_size`; the transform object | P1 (values identical) |
| Normalisation constants | `consts.py`, `_get_transform` literal `0.5`, unused `coco.img_transform` | the dataset's transform object, read by the attack | **P2** (B02) |
| `num_classes = 25499` | `inversefed/nn/models.py:171`, `nclass_dict` | dataset spec | **P2** (B26) |
| `image_norm` divisor `imsize_dict[dataset]²` | `:1510, 1514` | actual `H·W` of the tensor | **P2** (B12) |
| BERT special ids `101/102`, `'bert-base-uncased'`, `'openai/clip-vit-base-patch32'` | `text_utils.py`, `data_processing.py`, `run_*_rec.py`, `:253` | tokenizer attributes; `text.tokenizer`, `attack.prior.clip_model` config keys | P1 |
| `num_images == 1` assumptions | B22 sites | validated at startup (`ValueError` for `>1` until supported) | P1 (gate passes for all current configs) |
| Output/data roots `/home/ubuntu/mnt-disk/...`, relative `'N/A'` | every YAML and `.sh` | one `paths.*` config group with env override (local WSL vs AWS) | P1 |
| Module constants `save_interval=100`, `construct_group_mean_at=500`, `construct_gm_every=100`, text-convergence check every 50 iterations, orthogonal-defence epochs `[0..9]` | `reconstruction_algorithms.py:48-50, 1188, 2474`; `run_joint_mm_rec.py:581` | `logging.*`, `attack.*`, `defense.*` keys with the same defaults | P1 |
| `truncation=1` for BigGAN | `:431-434, 861, 2168` | `attack.prior.truncation: 1.0` | P1 |

## 10. Duplicated logic and dead code (Phase-1 candidates)

Duplicated: the two `run_*mm_rec.py` scripts (≈ 800 lines each, differ in ~80); three copies of the
`config_m` dict; the "model string → forward call → loss" dispatch repeated at ≥ 6 sites (true gradient,
closure, score, feature metric, training loop, `loss_steps`); the CLIP sentence-extraction block ×3 in the
closure; `invert_biggan` / `invert_stylegan2` in both the base and the joint class; intermediate-save
blocks ×3; normalisation constants in three places; 17 near-identical `mome_*` builders.

Candidate dead code (must be proven unreachable with coverage on the golden set before removal):
GGL/CMA-ES, GIAS, Yin, `FedAvgReconstructor` (broken, B19), StyleGAN2 paths (broken, B20), `dnnlib/`,
`torch_utils/` (StyleGAN2-ADA only), `FedCola/src/loaders/model.py`, `coco.txt_transform/img_transform`,
`inversefed/training`, the FL training loop (`skip_model_training: True` everywhere), CENSOR defences
(`defense_method: None` everywhere), `run_rec.py`.

## 11. Paper ↔ code/config discrepancies (need an owner decision, not a code guess)

1. **"Untrained network"** (§V-A) vs ImageNet-pretrained image path (B13).
2. **Committed configs do not reproduce the paper's headline settings.** DCBA: CIFAR YAML is `l_p=13, σ=3`
   (paper picks `σ=5`); COCO/Flickr YAMLs are `l_p=5, σ=5` (paper picks `l_p=7`, `σ=7` COCO / `σ=3`
   Flickr). CWSF is **off** in every committed YAML (`CLIP_confidence_loss: -1`,
   `CLIP_confidence_schedule: False`) while MMGIA fusion is on. Joint GAN-free YAMLs have
   `img_max_iterations: 20`, `txt_max_iterations: 20` (smoke values); unimodal BigGAN YAMLs
   `max_iterations: 100`. `restarts: 4` is not stated in the paper.
3. Text-side cross-modal term uses a noise image (B04) vs Alg. 1.
4. CLIP term carries no gradient (B01) vs the ELSS description ("constrain both unimodal search spaces").
5. "BERT embeddings": the victim uses a randomly initialised `BertEmbeddings` module with the
   `bert-base-uncased` tokenizer, not pretrained BERT.
6. Eq. (conf-weight) `ε` (B09); Eq. (global-conf) `min` is a config option, not the default (B10).
7. SSIM/LPIPS ranges (B03), COCO/Flickr PSNR space (B02).

## 12. Environment (measured 2026-11-26)

WSL2 Ubuntu (user `ubuntu`), 24 cores, 15 GB RAM, RTX 5070 Ti Laptop 12 GB (sm_120). `censor` env:
Python 3.10.19, torch `2.11.0.dev20260107+cu128`, torchvision 0.25 dev, transformers 4.57.3, timm 1.0.24,
pandas 1.5.3, numpy 1.26.4, evaluate 0.4.6, nevergrad 1.0.12, pytest 9.0.2. **Not installed:**
`hydra-core`, `omegaconf` (needed for §3 of the transfer doc), `ml_collections`, `einops`, `ujson`,
`torchtext` (the last four are off the run path). `env.yml`/`req_fed.txt` pin torch 2.0–2.2 and
transformers 4.23 and no longer describe the env. HF/timm caches hold `bert-base-uncased`,
`openai/clip-vit-base-patch32`, `vit_small_patch16_224.augreg_in21k_ft_in1k`; BigGAN-deep-256 weights are in
`./models/` (234 MB, untracked).

Probes (read-only, in the session scratchpad, not in the repo): `env_probe.py`, `probe_model.py`
(V2 normalisation, V3 patch size, V4 groups/pretrained, V5 None-grad params), `probe_clip.py` (B01),
`probe_dcba.py` (DCBA lists), `probe_static.py` (B18–B20).

## 13. Decisions needed before Phase 0b / 0c

> OWNER D1 — **Golden-baseline data.** CPU-deterministic goldens can run locally on CIFAR. The COCO/Flickr
> path (`_get_transform`, `fetch_coco`, B02) is a different code path and must be in the golden set.
> Recommended: copy a minimal COCO and Flickr30k subset into WSL (annotation JSONs, `coco_test_ids.npy` /
> Flickr id file, and the ~10 target images per dataset); alternative: capture those goldens on AWS CPU.

> OWNER D2 — **Paper ground truth.** Which run directories (on AWS) produced each table cell, and which
> result column (`layer12` vs `Best_first_12_layer`, B27) is reported? Their `experiment_config_*.yml`
> becomes the `experiment=` presets and the EXPERIMENTS.md run matrix.

> OWNER D3 — **Install `hydra-core` and `omegaconf`** into `censor` (pip, pinned). Recommended: yes.

> OWNER D4 — **Scope of the refactor.** Recommended: keep CENSOR defences and `run_rec.py` behind a
> `legacy/` boundary untouched; remove only paths proven unreachable from the paper's entry points
> (GGL/GIAS/Yin/StyleGAN2/FedAvg) — removal is itself a reviewed Phase-1 commit.

> OWNER D5 — **Git.** Recommended: branch `practices-migration` from `vm-alpha-FedCola@528f595`, tag
> `pre-refactor-baseline` on `528f595`; no commits until you review.

### Proposed golden set (Phase 0c; few targets, few steps, CPU, deterministic)

Superseded by the implemented set in `tests/golden/golden_set.yaml` (G1–G10, ids renumbered); the table below
is the original proposal.

| id | entry | config basis | victim | covers |
|---|---|---|---|---|
| G1 | joint | BigGAN CIFAR, CWSF on (`global_min`), `steps=[2]*13`, restarts 2, 1 target | d6 | CXGIA path, confidence, schedule |
| G2 | joint | BigGAN CIFAR, MMGIA fused | d6 | quality fusion |
| G3 | joint | GAN-free CIFAR, 5 + 5 iterations, fused on | d6 | IG / MMGIA |
| G4 | joint | BigGAN COCO (needs D1) | d6 | 0.5-normalisation path |
| G5 | mm | unimodal IMG GAN-free CIFAR, 5 iterations | d6 | `GradientReconstructor` geiping |
| G6 | mm | unimodal IMG BigGAN CIFAR (`gifd`) | d6 | base `invert_biggan` |
| G7 | joint | GAN-free CIFAR | `mome_resnet18_small` | ResNet, patch-size inference, None→0 grads |
| G8 | joint | BigGAN CIFAR tiny | d12 (`mome_small_patch16`) | depth |
| G9 | mm | text-only COCO/Flickr | d6 | **records the B18 crash** as a characterisation |

Capture is done by a wrapper (`scripts/capture_golden.py`) that runs the unchanged entry scripts via
`runpy` with determinism flags set and records `g_true` hashes, inits, per-step losses, reconstructions,
metric CSVs and RNG-state hashes by monkey-patching from outside, so Phase 0 changes no source file.

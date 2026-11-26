# Usage Guide — censor (CXGIA)

Practical reference: commands, configs, model registry, metrics and output files, **for the current
(pre-refactor) code**. No implementation details (`ROADMAP.md`); no research context (`MAIN_CONTEXT.md`);
the run matrix is in `EXPERIMENTS.md`.

> **Environment.** WSL Ubuntu, conda env `censor`. From Windows:
> `wsl -e bash -lc "cd /mnt/d/repos/censor && conda activate censor && <command>"`, or call
> `~/miniconda3/envs/censor/bin/python` directly.

## 1. Common runs

Every run is a shell wrapper that passes ~45 FedCola flags plus one YAML. Edit `root=` at the top of the
wrapper (it defaults to the AWS path `/home/ubuntu/mnt-disk/repos/censor/data/`, which needs the trailing
slash) and `output_dir` in the YAML.

```bash
# 1. CXGIA / GIFD (+MMGIA): BigGAN image + GAN-free text, FedCola-d6
bash run-joint-cifar-biggan.sh     # configs_joint_biggan_fedcola_cifar100_mm_img_txt.yml
bash run-joint-coco-biggan.sh      # configs_joint_biggan_fedcola_coco_mm_img_txt.yml
bash run-joint-flickr-biggan.sh    # configs_joint_biggan_fedcola_flickr_mm_img_txt.yml
# 2. IG / MMGIA (GAN-free joint)
bash run-joint-cifar.sh  ;  bash run-joint-coco.sh  ;  bash run-joint-flickr.sh
# 3. Unimodal image client (IG / GIFD)
bash run-cifar100-img.sh ;  bash run-cifar100-gen-img.sh ;  bash run-mm-img.sh ;  bash run-mm-gen-img.sh
# 4. Hydra entry (Phase 1) — same run loop as the wrappers; a run = one experiment preset + overrides
python scripts/run_attack.py experiment=golden_G1 +override.output_dir=/tmp/g1    # a golden preset
python scripts/run_attack.py experiment=golden_G1 paths=aws_g6 override.restarts=4 # change one knob
# 5. Golden baseline (Phase 0/1 of the migration) — CPU, deterministic
python scripts/make_synthetic_fixtures.py                 # COCO/Flickr layout fixtures (no real data)
python scripts/capture_golden.py --out captures/phase1/<name>_legacy   # re-capture the golden set (tests/golden/golden_set.yaml)
python scripts/verify_refactor_equivalence.py golden captures/phase1/<name>_legacy   # must say RESULT: IDENTICAL
python scripts/capture_golden.py --out captures/phase1/<name>_hydra --via run_attack   # same set through the Hydra entry
```

`run_joint_mm_rec.py` and `run_mm_rec.py` are thin shims over `src/pipeline/attack_run.py` (variants `joint`
and `mm`); their CLI and YAML format are unchanged. In a Hydra config, `override.<key>` changes a flat key of
the committed YAML named by `legacy_base`, `override.dcba: {mode: uniform|gaussian, total, peak_layer, sigma}`
generates `steps`, and `_meta.cli.--<flag>` sets a FedCola flag.

Known not to run today: text-only and GAN-free multimodal runs through `run_mm_rec.py`
(`run-mm-txt.sh`, `run-mm-img-txt.sh`, `run-flickr30k-txt.sh`, `run-flickr30k-mm-img-txt.sh`,
`run-cifar100-mm.sh`) — ledger B18.

### Which knobs switch the paper's methods (joint YAML)

| Method (paper) | `img_recon_method` | `CLIP_fused_loss` | `CLIP_confidence_loss` | `CLIP_confidence_schedule` |
|---|---|---|---|---|
| IG | `GAN_free` | `-1` | `-1` | `False` |
| IG + CLIP (MMGIA) | `GAN_free` | `0.01` | `-1` | `False` |
| GIFD | `GAN_based` | `-1` | `-1` | `False` |
| GIFD + MMGIA | `GAN_based` | `0.01` | `-1` | `False` |
| CWF (no scheduling) | `GAN_based` | `-1` | `0.01` | `False` |
| CXGIA (CWSF) | `GAN_based` | `-1` | `0.01` | `global_min` |

DCBA = the 13-entry `steps:` list (uniform `[1000]*13` = no DCBA). The YAMLs carry commented lists for
`σ ∈ {3,5,7,9}` and several peak layers. A negative weight means "off".

## 2. Switching the victim model

`--model_name` in the wrapper (registered by importing `FedCola.src.models.mome`):

| Name | Paper name | Image path | Depth | Notes |
|---|---|---|---|---|
| `mome_small_patch16_depth6` | FedCola-d6 | ViT-S/16 | 6 | primary victim |
| `mome_small_patch16` | FedCola-d12 | ViT-S/16 | 12 | complexity study |
| `mome_small_patch16_depth2` | — | ViT-S/16 | 2 | |
| `mome_resnet{18,34,50}_small` | — | ResNet → tokens | 12 | hybrid |
| `mome_resnet18_small_nopos` | — | ResNet, no pos-emb | 12 | |
| `mome_resnet{18,34,50}_full` | — | full ResNet, image blocks bypassed | 12 (text) | |

`--seq_len` must match the dataset (10 for CIFAR-100 captions, 20 for COCO/Flickr) — the attack's dummy
caption length is hardcoded from the dataset name (ledger B24).

## 3. Loading trained weights

`--pretrained` loads ImageNet ViT-S/16 weights into the image path (and the shared final norm); the text path
is always randomly initialised. The attack never trains the victim (`skip_model_training: True`).

## 4. Key configs (flat YAML)

| Key | Typical | Notes |
|---|---|---|
| `model` | `FedCola_IMG_TXT` | client type: `FedCola_IMG` / `FedCola_TXT` / `FedCola_IMG_TXT` |
| `dataset` | `CIFAR100_MM`, `Coco`, `Flickr30k` | `_img` / `_txt` suffix = unimodal client |
| `img_indices` / `txt_indices` | `fedcola_img_block_img_emb` / `fedcola_txt_block_txt_emb` | MSGI subsets |
| `steps`, `lr_io` | 13-lists | DCBA budget / per-stage peak lr (GAN path) |
| `img_max_iterations` / `txt_max_iterations` | — | GAN-free image budget / text budget |
| `restarts` | 4 | best restart chosen by gradient-match score |
| `total_variation`, `patch_prior`, `image_norm` | 1e-4, 1e-5, 1e-6 | image regularisers |
| `CLIP_*` | see §1 table | cross-modal term |
| `num_exp`, `target_id`, `target_id_increment` | 10, 10, 10 | targets = validation indices `10, 20, …` |
| `output_dir`, `exp_name` | — | run folder = `exp_name` + timestamp |

## 5. Evaluation metrics and output files

| Metric | Column | Space today |
|---|---|---|
| PSNR | `*_psnr` | de-normalised, clamped `[0,1]` |
| SSIM | `*_ssim` | victim-normalised tensors (B03) |
| LPIPS VGG / Alex | `*_lpips(vgg)`, `*_lpips(alex)` | victim-normalised tensors (B03) |
| image MSE | `*_mse_i` | de-normalised |
| BLEU, ROUGE, text convergence | `table_Metrics_Text.csv` | token strings |

**Report the `Best_first_12_layer_*` columns** for GIFD-based runs (owner decision D2).

| File | Location | Content |
|---|---|---|
| `table_Metrics.csv` | `epoch_0/` | one wide row per target, all result rows × metrics |
| `table_Metrics_Text.csv` | `epoch_0/` | BLEU / ROUGE / convergence per target |
| `<row>/<tid>_gen.png`, `<tid>_gen.txt` | `epoch_0/<row>/` | reconstruction |
| `<tid>_gt.png`, `<tid>_gt.txt` | `epoch_0/` | ground truth |
| `main.log`, `experiment_config_<ts>.yml` | run root | log, copy of the YAML |
| `legacy_config.yml`, `cli_args.json` | run root | byte copy of the `--config` consumed; parsed CLI flags |
| `config.yaml`, `config.txt` | run root (`run_attack.py` only) | resolved Hydra config; command + overrides to reproduce it |
| `target_selection.json` | run root | attacked dataset ids in order, per epoch / experiment |
| `runtime_report.json` | run root | status (`ok`/`error`/`interrupted`) + traceback, wall time, `set_seed` and victim `model_seed`, git commit, torch/CUDA, device, determinism flags — written even when the run crashes |

## 6. Data format

`--data_path ROOT/` (trailing slash). COCO: `ROOT/coco/{all_images/, annotations/captions_{train,val}2014.json,
annotations/instances_*.json, coco_{train,test}_ids.npy}`. Flickr30k: `ROOT/{train,test}.csv` (`|`-separated,
column ` comment`) and `ROOT/flickr30k_images/`. CIFAR-100: the YAML `data_path` (torchvision layout,
`N/A/cifar-100-python` locally). BigGAN weights: `./models/` (downloaded on first use).

## 7. Where the rest lives

| Need | Doc |
|---|---|
| Why the design is what it is | `MAIN_CONTEXT.md` |
| Status, bugs, layout | `ROADMAP.md` |
| Which runs make the paper | `EXPERIMENTS.md` |

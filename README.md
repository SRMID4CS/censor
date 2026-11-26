# censor — CXGIA: cross-modal prior-guided gradient inversion on multimodal FL

Attack-side research code for the paper *Cross-Modal Prior-Guided Inversion for Data Reconstruction in
Multimodal Federated Learning* (`docs/main.tex`). Threat model: an honest-but-curious server observes one
client's gradient for a single (image, caption) pair on FedCola and reconstructs both. Current objective:
the engineering-practices migration (`docs/REPO_PRACTICES_TRANSFER.md`) — survey and golden baseline done,
behaviour-preserving refactor next.

## What it does

It implements IG and GIFD (BigGAN-deep-256 with intermediate-layer optimisation) for FedCola image, text and
multimodal clients, the MMGIA quality-weighted CLIP term, and the paper's additions: modality-specific
gradient isolation (MSGI), confidence-weighted scheduling and fusion of the cross-modal term (CWSF) and a
Gaussian per-layer budget for the GAN search (DCBA). The repository started as a fork of CENSOR (NDSS'25);
its defences and older baselines are still present but untouched and out of scope.

See `ROADMAP.md` for status and the bug ledger, and `MAIN_CONTEXT.md` for the research context.

## Environment

WSL Ubuntu + conda env `censor` (Python 3.10, torch 2.11 nightly cu128 for the local sm_120 GPU; full
experiments on AWS g6.xlarge, NVIDIA L4). Always run Python from WSL:

```bash
wsl -e bash -lc "cd /mnt/d/repos/censor && conda activate censor && python ..."
```

`env.yml` / `req_fed.txt` are the original upstream pins and no longer describe the working env.

## Quick start

```bash
bash run-joint-cifar-biggan.sh       # GIFD-based multimodal attack on FedCola-d6, CIFAR-100 captions
bash run-joint-cifar.sh              # GAN-free (IG / MMGIA) multimodal attack
bash run-cifar100-img.sh             # unimodal image client, IG
python scripts/capture_golden.py --out golden && \
python scripts/verify_refactor_equivalence.py golden captures/phase0/noise_floor   # refactor safety net (CPU)
```

Set `root=` in the wrapper and `output_dir` in its YAML first (`USAGE.md` §1).

## Documentation map

| File | Purpose | Audience |
|---|---|---|
| `README.md` | What the repo is; quick start | Humans |
| `USAGE.md` | Commands, configs, models, metrics | Humans |
| `EXPERIMENTS.md` | The run grid and matrix | Humans |
| `MAIN_CONTEXT.md` | Research context and design (what/why) | LLMs + humans |
| `ROADMAP.md` | Status, implementation steps, bug ledger (how) | LLMs + humans |
| `CLAUDE.md` | Agent working rules (environment, workflow, deletion) | LLM agents |

`docs/` holds the migration plan, the Phase-0 survey and the paper; see `docs/README.md`.

## Datasets

| `dataset` | Corpus | Modalities | Caption length (`--seq_len`) |
|---|---|---|---|
| `CIFAR100_MM` / `CIFAR100` | CIFAR-100, caption "A {class} in the image." | img+txt / img | 10 |
| `Coco` / `Coco_img` / `Coco_txt` | MS-COCO 2014 captions | img+txt / img / txt | 20 |
| `Flickr30k` / `_img` / `_txt` | Flickr30k | img+txt / img / txt | 20 |

## Maintenance note

Every change updates the doc that owns it at the end of the change: `ROADMAP.md` daily (completed, open
issues, next tasks, a working command, config changes); `MAIN_CONTEXT.md` when the design changes;
`USAGE.md` / `EXPERIMENTS.md` when a command, key, output or the run matrix changes; this README when goals
or defaults change.

## Upstream

Forked from CENSOR, *Defense Against Gradient Inversion via Orthogonal Subspace Bayesian Sampling*
(NDSS 2025, [paper](https://kaiyuanzhang.com/publications/NDSS25_Censor.pdf)), which contains the IG, GI,
GGL, GIAS and GIFD attacks and the Noise, Clipping, Sparsification, Soteria and CENSOR defences
(`run_rec.py --config configs_biggan.yml`). The FedCola victim is adapted from
[FedCola](https://github.com/imguangyu/FedCola).

```bibtex
@inproceedings{zhang2025censor,
  title={CENSOR: Defense Against Gradient Inversion via Orthogonal Subspace Bayesian Sampling},
  author={Zhang, Kaiyuan and Cheng, Siyuan and Shen, Guangyu and Ribeiro, Bruno and An, Shengwei and Chen, Pin-Yu and Zhang, Xiangyu and Li, Ninghui},
  booktitle={32nd Annual Network and Distributed System Security Symposium, {NDSS} 2025},
  year = {2025},
}
```

Upstream acknowledgements: [Inverting Gradients](https://github.com/JonasGeiping/invertinggradients),
[ILO](https://github.com/giannisdaras/ilo), [GGL](https://github.com/zhuohangli/GGL),
[GIFD](https://github.com/ffhibnese/GIFD_Gradient_Inversion_Attack); BigGAN and StyleGAN2 PyTorch ports by
[rosinality](https://github.com/rosinality/stylegan2-pytorch).

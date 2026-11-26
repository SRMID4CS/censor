# Experiments — censor (CXGIA)

The run matrix and copy-paste commands for the paper `docs/main.tex`. How: `USAGE.md`. Why:
`MAIN_CONTEXT.md`.

> **OWNER:** the committed YAMLs are **not** the paper's settings (survey §11.2: DCBA peak/σ differ, CWSF off,
> smoke iteration counts). Until the paper's run directories are identified, the run ids below name the
> *intended* settings from the paper text; fill in the exact config per id when the AWS runs are located.

## 1. The grid (current code)

| Axis | Choices | Set by |
|---|---|---|
| Client type | image / text / multimodal | YAML `model`, `dataset` suffix |
| Dataset | CIFAR-100 (caption template), COCO, Flickr30k | YAML `dataset`, wrapper `--seq_len` |
| Victim | FedCola-d6, FedCola-d12, ResNet variants | wrapper `--model_name` |
| Image method | GAN-free (IG) / GAN-based (GIFD) | YAML `img_recon_method` |
| Cross-modal term | none / MMGIA quality / CWF / CWSF | YAML `CLIP_*` (`USAGE.md` §1) |
| DCBA | uniform / `(l_p, σ)` | YAML `steps` |
| MSGI subset | total / embedding / blocks / all-modality | YAML `img_indices`, `txt_indices` (`indices` for unimodal) |

Fixed for every run: batch size 1, 10 targets per dataset (validation indices `10, 20, …, 100`), Adam,
`restarts: 4`, cosine matching, `i_total = 13 000` for GIFD.

### Combinations that are hard errors (to be enforced in Phase 1)
- `num_images > 1` with any CLIP term (B22).
- `--seq_len` ≠ the dummy caption length.
- An MSGI subset that selects no parameter (e.g. `img_blocks` on a full-ResNet victim).

## 2. Prep once

```bash
# data under ROOT/ (see USAGE.md §6); BigGAN weights download to ./models/ on first use
python scripts/make_synthetic_fixtures.py           # only for golden / tests — never for results
```
Rung-1 round-trip check: not implemented yet (`ROADMAP.md` deferred).

## 3. The run matrix

### A — Ceilings (not implemented; run first once they exist)
A1 rung 1 per dataset · A2 BigGAN capacity ceiling per dataset.

### B — MSGI pre-study (Tables MSGI-image d6/d12, MSGI-text)
B1–B4 image subsets {total, embedding, blocks, all-image} × {CIFAR, COCO, Flickr} × {d6, d12}, GAN-free,
5000 image iterations. B5–B8 text subsets, 1000 text iterations, convergence iterations reported.

### C — Main comparison (Table mm_table_d6; d12 in Tables d6_vs_d12_*)
C1 IG · C2 IG+CLIP (MMGIA) · C3 GIFD · C4 CXGIA (GIFD + CWSF + DCBA), per dataset and victim depth.

### D — DCBA ablation (Tables dcba_sig_5 d6/d12, dcba_abl d6/d12)
D1 `l_p ∈ {1, 7, 13}`, `σ = 5` · D2 `σ ∈ {3, 5, 7}` at the chosen `l_p` (7 for COCO/Flickr, 13 for CIFAR).

### E — CWSF ablation (Table fusion_additions)
E1 GIFD · E2 + MMGIA quality · E3 + CWF · E4 + CWSF.

### F — Unrelated-pair study
F1 `unrelated_target_offset > 0`, multimodal, per dataset.

## 4. Minimum publishable set
C1–C4 on d6 for the three datasets, D2 at the chosen `l_p`, E1–E4, B1–B4 (d6).

## 5. Before reporting anything
- Report `Best_first_12_layer_*` for GIFD-based rows (owner decision D2); state `n` targets; mean ± SD.
- Same targets across compared methods (`target_id`, `target_id_increment`, `num_exp` identical).
- Shared components identical across compared methods: victim, `--pretrained`, seq_len, matching objective,
  TV / patch / image-norm weights, restarts, total budget.
- Check the open high-severity ledger items (`ROADMAP.md`: B01–B03) — they change how COCO/Flickr PSNR,
  every SSIM/LPIPS value and every CLIP-term row must be read.
- GPU runs are not bit-reproducible across sessions: never attribute a small delta to a code change without
  re-running the baseline in the same session.

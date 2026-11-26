# Multimodal gradient inversion on FedCola — Knowledge Base

Conceptual context for this repo. This document is the **what / why**, implementation-agnostic. For the
**how** (status, steps, bug ledger, file map) see `ROADMAP.md`; for running the code see `USAGE.md`; for the
run matrix see `EXPERIMENTS.md`. Written to be usable by LLM agents and readable by humans. Read the
Glossary first. The paper this code supports is `docs/main.tex`.

## What this repo is

An attack-side research codebase: given the gradient that one federated-learning client sends for a single
(image, caption) pair, reconstruct both the image and the caption. The victim is FedCola, a multimodal FL
architecture with modality-specific embeddings and modality-specific transformer stacks. The proposed
attack, **CXGIA**, combines a unimodal generative prior (BigGAN, searched layer by layer as in GIFD), a
cross-modal prior (CLIP), per-modality gradient subsets (MSGI), confidence-driven weighting and scheduling of
the cross-modal term (CWSF), and a Gaussian redistribution of the per-layer iteration budget (DCBA). The code
grew out of the CENSOR defence repository, whose defences and older baselines are still present but are not
part of the current study.

## Glossary

- **Victim:** the global FedCola model whose gradient is observed. Never trained by the attack.
- **FedCola-d6 / FedCola-d12:** the victim with 6 / 12 transformer blocks per modality (registry names
  `mome_small_patch16_depth6` / `mome_small_patch16`). ViT-S/16 image path, BERT-style text embedding,
  embedding dimension 384.
- **Client type:** image client (image only, classification head), text client (caption only), multimodal
  client (image + caption, contrastive loss between the two normalised CLS features).
- **True gradient `∇W`:** the gradient of the client loss on the private sample, w.r.t. every victim
  parameter, in the victim's parameter order. **Gradient currency:** that ordered list of tensors; every
  subset, distance and confidence is defined on it.
- **Dummy input:** the attacker's current image `x̂_i` (or latent `z` through a generator) and caption
  embedding sequence `x̂_t`, optimised so the **dummy gradient** `∇W'` matches `∇W`.
- **Gradient matching loss `L_grad`:** cosine distance between true and dummy gradient over a subset of
  parameters.
- **MSGI (modality-specific gradient isolation):** using a different parameter subset per modality: all
  image layers for the image, text transformer blocks (or all text layers) for the caption.
- **IG:** GAN-free baseline, optimise the image pixels directly. **GIFD:** GAN-based baseline, optimise a
  BigGAN latent, then each intermediate feature map in turn (**ILO**, one *layer stage* per generator
  layer). **MMGIA:** multimodal baseline, adds a CLIP term with quality-weighted fusion.
- **ELSS (extended latent space search):** BigGAN prior for the image + CLIP as a shared image–text prior.
- **Quality `Q_m`:** `1 − ‖∇W'_m − ∇W_m‖ / ‖∇W_m‖` (MMGIA). **Confidence `C_m`:** clamped cosine similarity of
  true and dummy gradient on modality `m`'s subset (CWSF). **Global confidence `C̄`:** minimum over
  modalities.
- **CWSF:** fusion weights `softmax(C_m / τ)` plus a decaying weight `λ(t) = λ0 · exp(−α · C̄)`.
- **DCBA:** per-layer-stage iteration counts `i_l ∝ exp(−(l − l_p)² / 2σ²)` normalised to a total budget
  `i_total`, peak layer `l_p`, bandwidth `σ`.
- **Restart:** an independent initialisation; the best restart is chosen by gradient-match score, never by a
  ground-truth metric.
- **Result row:** a reconstruction emitted by the attack. GIFD emits `layer{l}` (restart chosen within stage
  `l`) and `Best_first_{l}_layer` (best stage among `0..l`). **The reported number is
  `Best_first_{L−1}_layer`**, with `L` the number of generator layers (owner decision, 2026-11-26).
- **Golden baseline:** recorded outputs of the pre-refactor code on a small fixed set of runs; the reference
  that proves a refactor changed no number (`docs/REPO_PRACTICES_TRANSFER.md` §1).

## The approach

### Problem formulation

The client sends `∇W(x_i, x_t)`. The attacker solves, per modality `m`,
```
L_m = L_grad^m(subset_m) + R_m + λ_cross(t) · R_cross
```
with `R_i` = total variation + patch-boundary consistency for the image, no unimodal regulariser for text,
and `R_cross` = cosine distance between the modality's CLIP embedding and the fused embedding. The image
and the caption are optimised in parallel by separate optimisers so that the generator's changes do not
disturb the faster-converging text, and the text optimisation keeps its own free image copy because the
text gradient cannot be matched without some image input.

### Why each component exists

- **MSGI** exists because leakage is not uniform across layers: the paper's pre-study finds embedding-layer
  gradients inflate SSIM but carry little semantics, while full-modality gradients give the best perceptual
  reconstruction, and text converges fastest on text-block gradients.
- **The generative prior** replaces the pixel search space by the range of a natural-image generator; the
  layer-wise ILO search trades realism for fidelity as it moves to later layers.
- **The cross-modal prior** exploits that paired data is semantically aligned: once one modality is good,
  its CLIP embedding can anchor the other.
- **CWSF** exists because a cross-modal term that never decays keeps pulling fine details towards CLIP's
  coarse semantics; confidence decides when it has done its job. The minimum over modalities prevents a
  fast modality from switching it off early.
- **DCBA** exists because early BigGAN layers carry global semantics and late layers carry texture, so a
  uniform budget is not the best use of a fixed compute budget.

### Validation ladder

Read every attack number against ceilings, and run the ceilings first.
- **Rung 1 — pipeline round trip:** ground truth → victim preprocessing → inverse → saved image, no attack.
  Must be lossless. It isolates the data contract (normalisation, resizing) from the attack.
- **Rung 2 — prior capacity ceiling:** fit the BigGAN latent / ILO stages directly to the known target
  image (no victim, no gradient), same pipeline with one term swapped. **An attack row that beats rung 2
  means the pipeline is mis-wired.**
- **Rung 3 — the attack.**

Neither ceiling exists in the code yet (`ROADMAP.md`, roadmap seed).

## Design principles

### Threat model
Honest-but-curious server, single client, batch size 1, attacker knows the architecture, no batch-norm
statistics, labels unknown (the multimodal loss has no labels; the caption is part of what is
reconstructed).

### Preprocessing is dictated by the component that consumes it
The victim's own input transform defines the space the dummy image must live in, and the generator's
output convention (`tanh`, `[−1, 1]`) defines where it comes from. **The attack must read the victim's
normalisation from the same object the data loader uses, never from a second table** — two definitions of
"the same" normalisation silently differ (this is exactly ledger item B02 for COCO/Flickr).

### Normalisation levels are never conflated
Victim-input space (normalised), image space `[0, 1]`, generator space `[−1, 1]`, CLIP-processor space. Each
metric declares the space it is computed in; comparisons happen in image space.

### Split contract
Targets come from the validation split of each corpus; nothing in the attack is trained on them. BigGAN
(ImageNet) and CLIP (web data) are out-of-distribution priors.

### Preflight gates over post-hoc checking
Claims a result rests on (victim input space, text length = position-table length, subset non-empty,
batch size 1 where only 1 is supported) are asserted before compute.

### Reproducibility
One seed drives every RNG; CPU runs are bit-reproducible, GPU runs are not across sessions. A small
cross-run delta is never attributed to a code change without re-running the baseline in the same session.

### Metrics hygiene
PSNR, SSIM and LPIPS on the same `[0, 1]` image-space tensors (LPIPS rescaled to `[−1, 1]` internally);
compare against the exact ground truth the victim saw; report the selected result row
(`Best_first_{L−1}_layer`); text: exact match, BLEU, ROUGE, iterations to correct length and to perfect
match. The current code does not yet meet this (ledger B02, B03).

## Victim model zoo

FedCola builds one embedding and one transformer stack per modality and a shared final norm. Which blocks
exist decides which gradient subsets exist, which is why the zoo matters for invertibility: depth (d6 vs
d12) acts as an implicit defence for GAN-based inversion; ResNet image embeddings add spatial inductive
bias and remove patch structure (the patch prior is meaningless there); full-ResNet removes image
transformer blocks entirely.

## Evaluation metrics (conceptual)

| Metric | Axis | Ranking use |
|---|---|---|
| PSNR | pixel fidelity | yes |
| SSIM | local structure | yes, but inflated by embedding-layer-only reconstructions (MSGI finding) |
| LPIPS (VGG, Alex) | perceptual | primary for GAN-based comparisons |
| Text exact match / iterations to length / to perfect match | text recovery speed | MSGI text study |
| BLEU / ROUGE | text overlap | secondary |

## Novelty threads

N1 MSGI pre-study (in scope). N2 ELSS with BigGAN + CLIP (in scope). N3 CWSF (in scope). N4 DCBA (in scope).
N5 unrelated-pair study showing leakage is structural (in scope). N6 defences specific to multimodal FL
(deferred).

## Where the detail lives

| Need | Doc |
|---|---|
| Status, bug ledger, implementation steps | `ROADMAP.md` |
| Commands, configs, outputs | `USAGE.md` |
| Run matrix and reporting checklist | `EXPERIMENTS.md` |
| Phase-0 survey with evidence per bug | `docs/PHASE0_SURVEY.md` |
| Migration rules | `docs/REPO_PRACTICES_TRANSFER.md` |
| Paper | `docs/main.tex` |

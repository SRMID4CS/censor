# R0: ResNet victim sanity (report)

**Ran:** 2026-12-11, laptop (RTX 5070 Ti), commit 3af7548, `CODE_VERSION p2c-2026-12-10`.
**Cells:** {d6, rd6 = `resnet18_full_d6`} × {ig, ig_mmgia, gifd, gifd_mmgia, cxgia} × COCO × proxy id 1003, 2 600
steps, 1 restart: 10 jobs, 3.15 GPU-h. S0 was rerun first: 15/15 done, 0.17 GPU-h.
**Owner decision (2026-12-11):** ResNet moves to the backlog.
- The ResNet halves of X05, X05R and X06 are commented out in their defs, and the manifests were replanned to 60, 8
  and 40 jobs. The d6 run keys did not change.
- X18 has `priority: backlog`.

## Result: the image attack fails on rd6; the text attack works

| attack | LPIPS-VGG d6 | LPIPS-VGG rd6 | BLEU d6 | BLEU rd6 |
|---|---|---|---|---|
| ig | 0.816 | 0.819 | 1.00 | 1.00 |
| ig_mmgia | 0.818 | 0.825 | 0.75 | 0.66 |
| gifd | 0.573 | 0.660 | 0.00 | 1.00 |
| gifd_mmgia | 0.571 | 0.673 | 0.00 | 0.66 |
| cxgia | 0.625 | 0.651 | 0.27 | 0.86 |

- **Images:** on d6, GIFD, GIFD+MMGIA and CXGIA recover the target's shape and colours (two black suitcases on white).
  On rd6, every attack returns an unrelated scene. GIFD's best-loss image is a dog and the others show people.
  Contact sheets (local, untracked): `captures/prep/phaseD/r0_sheet.png` and `r0_rd6_es.png`.
- **Loss:** on rd6 the cosine gradient-match loss falls to about 0.005 within 200 steps for every attack, plain IG
  included, while the image stays unrelated. On d6 it stays at 0.04–0.06 while the image improves. Images unrelated
  to the target therefore already match the rd6 gradient almost perfectly.

## Cause: the rd6 image gradient carries almost no image information

Measured with `captures/prep/scripts/pd_r0_gradinfo.py`: one caption, two unrelated real images (R0 GT 1003 and S0
COCO GT 10), the victim in `eval()` mode with random init, as in `attack_run.py:443`.

| | d6 | rd6 |
|---|---|---|
| cosine between the two images' image-side gradients | 0.44 | **0.964** |
| largest share of the gradient norm² | cls_token / pos_embed 97 % (cosine 0.85) | projection 74 % (0.989), layer4 18 % (0.951) |
| layers that tell the images apart | patch embed (−0.22), blocks (≈ −0.1) | conv1 (0.21), layer1 (0.43): **< 1 % of the norm** |

- A random-init ResNet-18 in `eval()` mode keeps BatchNorm at its initial statistics, so nothing normalises the
  activations. It maps any image to nearly the same pooled feature.
- The single cosine over all image parameters is dominated by `projection` and `layer4`, so almost any image
  satisfies it.
- The attack loop is not at fault: it is the same code that works on d6, and the text side works on rd6.

## Options when the backlog item is picked up
1. MSGI on rd6 with the early or mid subsets (`grp:img_embedding.conv1+…layer1`, `grp:…layer2+…layer3`). A GIFD
   check costs about 0.75 GPU-h.
2. A pretrained image path (reverses the owner's 2026-12-10 random-init decision).
3. Per-layer normalised matching (changes the method; not recommended).

## Tooling issue found (ledger B55)
`aggregate.py` refuses R0's `model` comparison, because its true-gradient check (V4) assumes both sides of a pair
attacked the same gradient. X11's `unrelated` pairing has the same problem: the unrelated caption is part of the
victim's own training pair. Proposed fix: an opt-in `same_gradient: false` flag on those `compare` entries.

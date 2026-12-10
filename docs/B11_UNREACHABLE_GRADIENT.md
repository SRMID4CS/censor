# B11 — the text gradient block the attack can never match

Ledger: `ROADMAP.md` B11 (fixed 2026-12-05). Related: B10 (confidence schedule), B09 (ε in Eq. conf-weight),
B38 (early stopping). Code: `src/attack/closure.py` (`reachable_target`, `ClosureMixin._match_target`).
Tests: `tests/attack/test_reachable.py`. Evidence runs: `captures/phase2/b11_tiny/`.

## 1. What was wrong

The attack recovers a caption by making a dummy caption produce the same gradient as the victim's real one.

- **The victim** reads the real caption as **token ids**. BERT looks the ids up in its word-embedding table
  (`embeddings.1.text_embeddings.word_embeddings.weight`, 30522 × 384), so the true gradient has a non-zero block
  for that table (only the rows of the tokens in the caption).
- **The attack** optimises the caption as **continuous embeddings** (`inputs_embeds`), which skip the table.
  The dummy gradient for the table is `None`; the closure turned it into zeros.
- The text parameter set the attack compares (`txt_embedding` + `txt_blocks`, and every MSGI subset that
  contains `txt_emb` or `def`) still included the table.

So one part of the target could never be matched, whatever the caption. Even the **perfect** caption scored:

    C_txt  = cos(dummy, true)          <= sqrt(1 - s)   (s = the table's share of ||true text gradient||²)
    Q_txt  = 1 - ||dummy - true|| / ||true||   < 1
    text matching cosine loss                  > 0

Where the cap enters (in principle; §3 has the measured size):

- **CXGIA / CWSF:** λ(t) = λ0 · exp(−α · min(C_img, C_txt)) (Eq. global-conf l.575, dynamic-conf-schedule l.586 in
  `docs/main.tex`), and the fusion weights w_m = softmax(C_m / τ).
- **IG+MMGIA / GIFD+MMGIA:** the fusion weights use Q_txt, capped the same way.
- **MSGI text rows** (Total / Embedding / All-text subsets): scores capped.
- **Early stopping (B38):** a rule "stop the text optimiser when C_txt ≥ θ" could never fire for θ above the cap.

Image matching and C_img were not affected (the image path has no such table).

## 2. How it works now

Before comparing, the closure asks autograd which parameters the dummy input reaches. Every parameter whose
dummy gradient is `None` is set to **zero in the target as well** (`reachable_target`). A zero on both sides
drops out of every dot product and norm, so the scores measure only what the attack can actually match:

    perfect caption  ->  C_txt = 1, Q_txt = 1, text matching loss = 0      (tests/attack/test_reachable.py)

- Detection is automatic (`grad is None`), not a hard-coded parameter name, so it also covers other victims.
- Applied everywhere the target is compared: the matching loss, C_m, Q_m and the restart score (`_score_trial`).
- The masked target is built once per target and cached (no per-step copy of the 30522 × 384 block).
- Each run logs one line: `[B11] excluded N unreachable parameter(s) ... -> pre-fix C_txt ceiling X`.
- The word-table gradient also reveals which tokens the caption contains. The attack does not use that (threat-model
  choice, not part of this fix).

## 3. How big it was (measured 2026-12-05): small

The fix is correct, but on the paper's FedCola victims the excluded block is tiny: the word table holds
**≈ 0.02 % of ||true text gradient||²**, so the old cap on C_txt was **0.9999** (d6: COCO, Flickr, CIFAR-100; d12 COCO:
0.01 %, cap 1.0000; 3 targets each, identical per target). Reason: the table's gradient is non-zero only on the ~10–20
rows of the caption's tokens, while the text blocks' gradients are dense.

In a short CXGIA run (COCO id 10, d6, 1300 steps, both settings; `C_m` traced every closure call):

| | C_txt at 10 % / 50 % / end | C_img at end | which modality is min(C_img, C_txt) | λ(t)/λ0 at end |
|---|---|---|---|---|
| fixed | 0.9960 / 0.9995 / 0.9998 | 0.972 | image, 100 % of steps | 0.143 |
| pre-fix | 0.9964 / 0.9996 / 0.9997 | 0.973 | image, 100 % of steps | 0.143 |

- The schedule is driven by the **image** confidence, never the text one, so the cap never touched λ(t).
- The text matching gradient gains a constant factor k = 1/0.9999 ≈ 1.0001: negligible.
- Final metrics differ between the two runs (PSNR 9.1 vs 10.7; caption "a man on a bicycle riding on to a train" vs
  "a man on a bicycle investigator tibetan to a bicycle"): within the recorded run-to-run spread of short runs
  (identical λ 0.1 settings: PSNR 16.9–18.3, text F1 ± 0.1; docs/EXPERIMENTS_v1.md §3.0). A 1e-4 change in the text step
  flips a token, and the trajectories then diverge. Not evidence for or against the fix.

So the survey's "shifts CWSF's λ(t)" (Phase 0) is true in kind but not in size. What the fix does matter for:

- early stopping on C_txt (B38): a θ_txt like 0.9995 is reachable now and was right at the old cap;
- other victims or tokenisers with a larger share (the `[B11]` log line prints it for every target).

Side finding (B38 input): C_txt reaches 0.996 within the first 10 % of the run and C_img plateaus around 0.97, so
the text optimiser is the clear candidate to stop early.

## 4. Evidence

- `captures/phase2/b11_tiny/{fixed,legacy_b11}/` — the two runs above; `conf_trace.json` = every (C_img, C_txt).
- `captures/phase2/b11_share/` — the `[B11]` share line for COCO / Flickr / CIFAR-100 d6 and COCO d12.
- Unit tests: `tests/attack/test_reachable.py` (perfect caption: C = 1 with the fix, = the cap without).

## 5. Switch

`match_reachable_only` (flat key, default `true`; `configs/attack/phase2_defaults.yaml`). `false` reproduces the old
behaviour exactly; the golden presets pin it (`src/attack/constants.LEGACY_PINS`).

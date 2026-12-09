"""B16 (Phase 2): the text metrics of the run loop (BLEU, ROUGE; `src/pipeline/attack_run.py`).

Flat key `text_metrics`:
  clean   (default) score the caption only: the tokens after the first [CLS] up to the first [SEP], special tokens
          dropped (ids / strings from the tokenizer), on both the reconstruction and the ground truth; one row of
          metrics per result entry (`<entry>_bleu`, `<entry>_rouge1`, ...) next to the last entry's unprefixed columns.
  legacy  (golden pin) the raw strings, [CLS] / [SEP] / [PAD] and the text after the reconstruction's first [SEP]
          included: an exact COCO caption scored BLEU 0.348, ROUGE-L 0.615 (captures/phase2/b38_cmp, ledger B16).
Either way the scorers are loaded once per process (they were loaded from the Hugging Face hub once per target).
"""
from __future__ import annotations

from src.attack.constants import TEXT_METRICS_MODES  # noqa: F401  (clean, legacy)

ENTRY_KEYS = ("bleu", "rouge1", "rouge2", "rougeL", "rougeLsum")   # the per-entry columns

_SCORERS = {}


def scorers():
    """(bleu, rouge) `evaluate` metrics, loaded on first use."""
    if not _SCORERS:
        import evaluate
        _SCORERS["bleu"] = evaluate.load("bleu")
        _SCORERS["rouge"] = evaluate.load("rouge")
    return _SCORERS["bleu"], _SCORERS["rouge"]


def caption(tokens, tokenizer):
    """The caption in a token sequence: after the first [CLS] (if any) up to the first [SEP] after it (if any), special
    tokens dropped, joined by the tokenizer. `tokens` = token strings or ids."""
    if tokens and not isinstance(tokens[0], str):
        tokens = tokenizer.convert_ids_to_tokens([int(t) for t in tokens])
    tokens = list(tokens)
    start = tokens.index(tokenizer.cls_token) + 1 if tokenizer.cls_token in tokens else 0
    end = tokens.index(tokenizer.sep_token, start) if tokenizer.sep_token in tokens[start:] else len(tokens)
    special = set(tokenizer.all_special_tokens)
    return tokenizer.convert_tokens_to_string([t for t in tokens[start:end] if t not in special]).strip()


def score(prediction, reference):
    """BLEU and ROUGE of one prediction against one reference: {bleu, precisions, brevity_penalty, length_ratio,
    translation_length, reference_length, rouge1, rouge2, rougeL, rougeLsum}. An empty prediction scores BLEU 0
    (`evaluate`'s BLEU divides by its length)."""
    bleu, rouge = scorers()
    if prediction.strip():
        b = bleu.compute(predictions=[prediction], references=[reference])
    else:
        ref_len = bleu.compute(predictions=[reference], references=[reference])["reference_length"]
        b = dict(bleu=0.0, precisions=[0.0] * 4, brevity_penalty=0.0, length_ratio=0.0, translation_length=0,
                 reference_length=ref_len)
    return {**b, **rouge.compute(predictions=[prediction], references=[reference])}


def entry_columns(entry, metrics):
    """The per-entry columns of one result entry: `<entry>_<key>` for ENTRY_KEYS."""
    return {f"{entry}_{k}": metrics[k] for k in ENTRY_KEYS}

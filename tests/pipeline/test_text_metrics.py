"""B16: the run loop's text metrics (src/pipeline/text_metrics.py).

T-B16a  `caption` keeps the tokens between the first [CLS] and the first [SEP], drops special tokens, takes ids or strings
T-B16b  the measured bug: an exact caption scored BLEU 0.348 / ROUGE-L 0.615 on the raw strings, 1 / 1 on the captions
T-B16c  an empty caption scores BLEU 0 (evaluate's BLEU raises ZeroDivisionError on it) and ROUGE 0
T-B16d  per-entry columns are `<entry>_<key>`; the run-loop key is validated; the golden pin is 'legacy'
"""
from __future__ import annotations

import pytest

from src.attack.constants import LEGACY_PINS, TEXT_METRICS_MODES
from src.config.validate import validate_legacy_cfg
from src.pipeline import text_metrics

GT_TEXT = "a man on a bicycle riding next to a train"
# the strings of captures/phase2/b38_cmp/ig_mmgia (COCO id 10): the reconstruction is exact up to its first [SEP]
RAW_GT = "[CLS] a man on a bicycle riding next to a train [SEP] [PAD] [PAD] [PAD] [PAD] [PAD] [PAD] [PAD] [PAD]"
RAW_GEN = "[CLS] a man on a bicycle riding next to a train [SEP] man carole currency leg to★ [SEP] cantata"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased not in the local HF cache")


@pytest.fixture(scope="module")
def scored():
    try:
        text_metrics.scorers()
    except Exception as e:   # evaluate fetches its metric scripts from the hub on first use
        pytest.skip(f"evaluate bleu / rouge not loadable: {e}")
    return text_metrics


def test_b16a_caption(tok):
    ids = tok(GT_TEXT, padding="max_length", max_length=20)["input_ids"]   # [CLS] ... [SEP] [PAD]*8
    assert text_metrics.caption(ids, tok) == GT_TEXT
    gen = ["[CLS]"] + tok.tokenize(GT_TEXT) + ["[SEP]", "man", "carole", "[SEP]", "cantata"]
    assert text_metrics.caption(gen, tok) == GT_TEXT
    assert text_metrics.caption(tok.tokenize(GT_TEXT), tok) == GT_TEXT            # no [CLS] / [SEP]: all of it
    assert text_metrics.caption(["[CLS]", "[SEP]", "a"], tok) == ""
    assert text_metrics.caption(["a", "[PAD]", "man", "[UNK]"], tok) == "a man"   # specials dropped anywhere


def test_b16b_raw_strings_vs_captions(tok, scored):
    raw = scored.score(RAW_GEN, RAW_GT)
    assert raw["bleu"] == pytest.approx(0.348, abs=1e-3) and raw["rougeL"] == pytest.approx(0.615, abs=1e-3)
    clean = scored.score(text_metrics.caption(RAW_GEN.split(), tok), text_metrics.caption(RAW_GT.split(), tok))
    assert clean["bleu"] == pytest.approx(1.0) and clean["rougeL"] == pytest.approx(1.0)


def test_b16c_empty_caption(scored):
    s = scored.score("", GT_TEXT)
    assert s["bleu"] == 0.0 and s["translation_length"] == 0 and s["reference_length"] > 0
    assert s["rougeL"] == 0.0


def test_b16d_columns_validation_pin():
    m = dict(bleu=0.5, precisions=[1, 0, 0, 0], rouge1=0.1, rouge2=0.2, rougeL=0.3, rougeLsum=0.4)
    assert text_metrics.entry_columns("Best_first_12_layer", m) == {
        "Best_first_12_layer_bleu": 0.5, "Best_first_12_layer_rouge1": 0.1, "Best_first_12_layer_rouge2": 0.2,
        "Best_first_12_layer_rougeL": 0.3, "Best_first_12_layer_rougeLsum": 0.4}
    assert LEGACY_PINS["text_metrics"] == "legacy" and TEXT_METRICS_MODES == ("clean", "legacy")
    for mode in TEXT_METRICS_MODES:
        validate_legacy_cfg({"optim": "joint", "text_metrics": mode})
    with pytest.raises(ValueError, match="B16"):
        validate_legacy_cfg({"optim": "joint", "text_metrics": "raw"})

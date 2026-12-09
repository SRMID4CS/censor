"""B40: the text convergence record (src/attack/text_convergence.py) and the chosen-restart index (choose_optimal).

T-B40a  one record per restart: the step a restart first had the true length / the exact caption, -1 = never
T-B40b  `reported(t)` is restart t's record (a copy); `all_perfect` = some restart matches every image
T-B40c  new_tracker: None for 'legacy', a non-text model or no ground truth; unknown modes raise; validation; pin
T-B40d  choose_optimal records the restart it returns (self.last_optimal_index)
"""
from __future__ import annotations

import types

import pytest
import torch

from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack.constants import LEGACY_PINS, TEXT_CONVERGENCE_MODES
from src.attack.gifd import GIFDMixin
from src.attack.text_convergence import TextConvergence, new_tracker
from src.config.validate import validate_legacy_cfg

GT_TEXT = "a man on a bicycle"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased not in the local HF cache")


@pytest.fixture(scope="module")
def setup(tok):
    torch.manual_seed(0)
    emb = types.SimpleNamespace(word_embeddings=torch.nn.Embedding(tok.vocab_size, 16))
    gt = torch.tensor([tok(GT_TEXT, padding="max_length", max_length=10)["input_ids"]])   # [1, 10]
    W = emb.word_embeddings.weight.detach()

    def cap(ids):   # an embedding sequence that de-embeds exactly to `ids` ([1, seq, dim])
        return W[torch.tensor(ids)].unsqueeze(0)
    return emb, gt, cap


def test_b40a_b_per_restart_records(tok, setup):
    emb, gt, cap = setup
    ids = gt[0].tolist()                                     # [CLS] a man on a bicycle [SEP] [PAD]*3
    right_len_wrong_word = [ids[0], tok.convert_tokens_to_ids("dog")] + ids[2:]
    tc = TextConvergence(2, gt, tok, emb)
    assert tc.records[0][0]["true_length"] == 7
    tc.observe(0, 0, cap(right_len_wrong_word))             # restart 0: right length, wrong word
    tc.observe(1, 0, cap([ids[0]] + [ids[1]] * 9))          # restart 1: no [SEP] -> no length yet
    tc.observe(1, 1, cap(ids))                               # restart 1: exact at step 1
    tc.observe(0, 5, cap(ids))                               # restart 0: exact at step 5
    r0, r1 = tc.reported(0)[0], tc.reported(1)[0]
    assert (r0["length_infered"], r0["length_iter"], r0["perfect_match"], r0["perf_iter"]) == (True, 0, True, 5)
    assert (r1["length_infered"], r1["length_iter"], r1["perfect_match"], r1["perf_iter"]) == (True, 1, True, 1)
    assert tc.all_perfect()
    tc.reported(0)[0]["perf_iter"] = 99                      # a copy
    assert tc.records[0][0]["perf_iter"] == 5
    never = TextConvergence(1, gt, tok, emb)
    never.observe(0, 0, cap(right_len_wrong_word))
    assert never.reported(0)[0]["perf_iter"] == -1 and not never.all_perfect()


def test_b40c_tracker_switch(tok, setup):
    emb, gt, _ = setup
    holder = types.SimpleNamespace(get=lambda k, d=None: {"ground_truth_text": gt, "bert_tokenizer": tok,
                                                          "bert_embedding": emb}.get(k, d))
    cfg = {"model": "FedCola_IMG_TXT", "init_text": "random", "text_convergence": "reported"}
    assert isinstance(new_tracker(cfg, 3, holder), TextConvergence)
    assert new_tracker({**cfg, "text_convergence": "legacy"}, 3, holder) is None
    assert new_tracker({**cfg, "model": "FedCola_IMG"}, 3, holder) is None
    assert new_tracker({**cfg, "init_text": "ground_truth"}, 3, holder) is None
    assert new_tracker(cfg, 3, types.SimpleNamespace(get=lambda k, d=None: d)) is None
    with pytest.raises(ValueError, match="B40"):
        new_tracker({**cfg, "text_convergence": "first"}, 3, holder)
    assert DEFAULT_CONFIG["text_convergence"] == "reported" and LEGACY_PINS["text_convergence"] == "legacy"
    for mode in TEXT_CONVERGENCE_MODES:
        validate_legacy_cfg({"optim": "joint", "text_convergence": mode})
    with pytest.raises(ValueError, match="B40"):
        validate_legacy_cfg({"optim": "joint", "text_convergence": "first"})


def test_b40d_choose_optimal_records_the_restart():
    scores = {0: 3.0, 1: 1.0, 2: 2.0}
    fake = types.SimpleNamespace(config={"restarts": 3, "model": "FedCola_IMG_TXT"}, input_data=None,
                                 generative_model_name=None,
                                 _score_trial=lambda x, inp, lab, indices=None: torch.tensor(scores[int(x.item())]))
    xs = [torch.tensor(float(t)) for t in range(3)]
    labels = [torch.tensor(10.0 + t) for t in range(3)]
    _, score, x, _, lab = GIFDMixin.choose_optimal(fake, xs, labels, indices="txt")
    assert fake.last_optimal_index == 1 and score == 1.0 and float(x) == 1.0 and float(lab) == 11.0

"""B11: matching / C_m / Q_m use only parameters the dummy input can reach; B10: unknown confidence schedules refused.

T-B11a  a victim fed token ids (true gradient) vs a dummy fed embeddings: the embedding table's dummy gradient is None.
        Legacy (None -> zeros vs the full target): even the EXACT ground-truth embeddings score C < 1 (the ceiling
        sqrt(1 - share)), Q < 1, cosine cost > 0. With reachable_target: C = 1, Q = 1, cost = 0.
T-B11b  _match_target: `match_reachable_only: false` returns the target unchanged (legacy); no unreachable parameter ->
        unchanged; otherwise the masked target, cached per target
T-B10a  CLIP_confidence_schedule / CLIP_conf_shed_decay: unknown values (incl. true) are refused before a run
"""
from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack.closure import ClosureMixin, reachable_target
from src.attack.confidence import ConfidenceFusionMixin
from src.attack.costs import reconstruction_costs
from src.config import validate_legacy_cfg


class _Victim(nn.Module):
    """Word table + position table + head: the shape of the FedCola text path (BertEmbeddings, ids vs inputs_embeds)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.word = nn.Embedding(50, 8)
        self.pos = nn.Parameter(torch.randn(4, 8, generator=g))
        self.head = nn.Linear(8, 3)

    def forward(self, ids=None, embeds=None):
        e = self.word(ids) if ids is not None else embeds
        return self.head(torch.tanh(e + self.pos)).pow(2).sum()


def _grads():
    torch.manual_seed(0)
    m = _Victim()
    ids = torch.tensor([3, 17, 9, 42])
    true = list(torch.autograd.grad(m(ids=ids), m.parameters()))
    exact = m.word.weight[ids].detach().clone()                       # the dummy at the perfect caption
    raw = torch.autograd.grad(m(embeds=exact), m.parameters(), allow_unused=True)
    return m, true, raw


def test_b11a_unreachable_block_caps_confidence_and_mask_removes_it():
    m, true, raw = _grads()
    unreachable = [g is None for g in raw]
    w = [n for n, _ in m.named_parameters()].index("word.weight")
    assert unreachable == [k == w for k in range(4)]                  # word table: None for the embeddings dummy
    assert true[w].abs().sum() > 0                                    # ... but non-zero in the true gradient
    dummy = [g if g is not None else torch.zeros_like(p) for g, p in zip(raw, m.parameters())]
    idx = list(range(len(true)))
    share = true[w].pow(2).sum() / sum(t.pow(2).sum() for t in true)
    c_legacy = ConfidenceFusionMixin.compute_confidence(None, dummy, true, idx)
    assert c_legacy < 0.999 and c_legacy == pytest.approx((1 - share).sqrt().item(), rel=1e-5)   # the B11 ceiling
    assert ConfidenceFusionMixin.compute_quality(None, dummy, true, idx) < 0.999
    assert reconstruction_costs([dummy], true, cost_fn="sim") > 1e-3

    target = reachable_target(true, unreachable)
    assert all(torch.equal(target[k], true[k]) for k in range(4) if k != w) and not target[w].any()
    assert ConfidenceFusionMixin.compute_confidence(None, dummy, target, idx) == pytest.approx(1, abs=1e-6)
    assert ConfidenceFusionMixin.compute_quality(None, dummy, target, idx) == pytest.approx(1, abs=1e-6)
    assert reconstruction_costs([dummy], target, cost_fn="sim") == pytest.approx(0, abs=1e-6)


def test_b11b_match_target_switch_and_cache():
    m, true, raw = _grads()
    obj = types.SimpleNamespace(model=m, config={"match_reachable_only": False})
    obj._log_unreachable = lambda *a: None
    assert ClosureMixin._match_target(obj, true, raw) is true                  # legacy: unchanged
    obj.config["match_reachable_only"] = True
    assert ClosureMixin._match_target(obj, true, [torch.ones(1)] * 4) is true  # nothing unreachable
    a = ClosureMixin._match_target(obj, true, raw)
    w = [n for n, _ in m.named_parameters()].index("word.weight")
    assert a is not true and not a[w].any() and all(a[k] is true[k] for k in range(4) if k != w)
    assert ClosureMixin._match_target(obj, true, raw) is a                     # cached for the same target
    assert DEFAULT_CONFIG["match_reachable_only"] is True


_BASE = {"optim": "GAN_free"}


@pytest.mark.parametrize("bad", [{"CLIP_confidence_schedule": "global_mean"}, {"CLIP_confidence_schedule": True},
                                 {"CLIP_confidence_schedule": "None"}, {"CLIP_conf_shed_decay": "linear"},
                                 {"match_reachable_only": "false"}])
def test_b10a_unknown_schedule_refused(bad):
    with pytest.raises(ValueError):
        validate_legacy_cfg({**_BASE, **bad})


@pytest.mark.parametrize("ok", [{"CLIP_confidence_schedule": False}, {"CLIP_confidence_schedule": "global_min"},
                                {"CLIP_confidence_schedule": "global_avg"},
                                {"CLIP_confidence_schedule": "modality_specific"}, {"CLIP_conf_shed_decay": "bell"},
                                {"match_reachable_only": True}])
def test_b10a_known_values_accepted(ok):
    validate_legacy_cfg({**_BASE, **ok})

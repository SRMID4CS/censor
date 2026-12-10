"""clip_cache (speed_optimizations Phase 2; src/attack/clip_cache.py).

TC1  ClipCache: text entries computed once per key (LRU bound); the image entry only for an EQUAL image, and the stored
     copy is immune to later in-place changes of the caller's tensor
TC2  clip_text_embedding_st(z_exact=...) == clip_text_embedding_st() when z_exact is the exact embedding
TC3  the closure with clip_cache on == off (loss and gradient, image and text side, float64), with fewer CLIP calls:
     one image + one text embedding for an image-closure / text-closure pair on the same image and caption
"""
from __future__ import annotations

import types

import pytest
import torch

import src.attack.closure as Cl
import src.attack.cross_modal as CM
from src.attack.clip_cache import ClipCache
from utils.data_holder import DataHolder

from tests.attack.test_fast_closure import _Rec, _setup  # the FedCola-shaped float64 harness

D = torch.float64


def test_tc1_text_lru_and_image_equality():
    c, n = ClipCache(max_text=2), {"k": 0}

    def comp():
        n["k"] += 1
        return torch.ones(3, requires_grad=True) * n["k"]
    a = c.text("a", comp); assert c.text("a", comp) is a and n["k"] == 1 and not a.requires_grad
    c.text("b", comp); c.text("c", comp)                                    # "a" evicted (LRU, size 2)
    c.text("a", comp); assert n["k"] == 4
    x = torch.rand(1, 3, 4, 4); z = torch.rand(1, 8)
    c.image_put(x, z)
    assert torch.equal(c.image_get(x.clone()), z)
    assert c.image_get(x + 1e-6) is None and c.image_get(torch.rand(1, 3, 5, 5)) is None
    x_orig = x.clone()
    x.add_(1.0)                                                              # caller mutates its tensor afterwards
    assert c.image_get(x) is None and c.image_get(x_orig) is not None


def test_tc2_st_with_given_exact(monkeypatch):
    exact = torch.nn.functional.normalize(torch.rand(1, 8, dtype=D), dim=-1)
    calls = {"exact": 0}

    def fake_exact(*a, **k):
        calls["exact"] += 1
        return exact.clone()
    emb = torch.rand(5, 6, dtype=D, requires_grad=True)
    monkeypatch.setattr(CM, "clip_text_embedding", fake_exact)
    monkeypatch.setattr(CM, "clip_text_surrogate",
                        lambda m, p, te, *a: torch.nn.functional.normalize(te.sum(0, keepdim=True)[:, :6] @ torch.ones(6, 8, dtype=D), dim=-1))
    a = CM.clip_text_embedding_st(None, None, "x", emb, None, None, "auto", "cpu")
    b = CM.clip_text_embedding_st(None, None, "x", emb, None, None, "auto", "cpu", z_exact=exact)
    assert calls["exact"] == 1 and torch.equal(a, b)
    ga, = torch.autograd.grad(a.sum(), emb); gb, = torch.autograd.grad(b.sum(), emb)
    assert torch.equal(ga, gb)


@pytest.fixture
def clip_stubs(monkeypatch):
    calls = {"img": 0, "txt": 0}
    W = torch.randn(3 * 7 * 7, 8, dtype=D, generator=torch.Generator().manual_seed(4))

    def img(model, proc, x, dev):
        calls["img"] += 1
        z = x.reshape(x.shape[0], -1) @ W
        return z / z.norm(dim=-1, keepdim=True)

    def txt(model, proc, text, dev):
        calls["txt"] += 1
        g = torch.Generator().manual_seed(len(text) * 31 + sum(map(ord, text)))
        z = torch.randn(1, 8, dtype=D, generator=g)
        return z / z.norm(dim=-1, keepdim=True)
    monkeypatch.setattr(Cl, "clip_image_embedding", img)
    monkeypatch.setattr(Cl, "clip_text_embedding", txt)
    monkeypatch.setattr(CM, "clip_text_embedding", txt)
    monkeypatch.setattr(CM, "clip_text_surrogate", lambda m, p, te, *a: torch.nn.functional.normalize(
        te.sum(0, keepdim=True)[:, :6] @ torch.ones(6, 8, dtype=D), dim=-1))
    monkeypatch.setattr(Cl, "de_embed_text", lambda *a, **k: ("[CLS] a red bus [SEP]", None))
    dh = DataHolder()
    old = {k: dh.get(k) for k in ("bert_embedding", "bert_tokenizer")}
    dh.set("bert_embedding", types.SimpleNamespace(word_embeddings=types.SimpleNamespace(weight=None)))
    dh.set("bert_tokenizer", None)
    yield calls
    for k, v in old.items():
        dh.set(k, v)


def _pair(rec, x0, t0, true):
    """One GAN-path step's closures: image closure, then the text closure on the same image and caption."""
    out = []
    for side in ("img", "txt"):
        x, t = x0.clone().requires_grad_(side == "img"), t0.clone().requires_grad_(side == "txt")
        own = x if side == "img" else t
        loss = rec._gradient_closure(torch.optim.SGD([own], lr=0.0), x, [true], t, [0] * 7,
                                     indices=f"fedcola_{side}_block_{side}_emb", modality=side, side=side)()
        out.append((loss.detach(), own.grad.detach().clone()))
    return out


@pytest.mark.parametrize("fast", [False, True])
def test_tc3_closure_cache_on_equals_off(clip_stubs, fast):
    rec, true, x0, t0 = _setup(CLIP_loss=0.1, CLIP_grad_mode="full", init_text="smart", fast_closure=fast)
    rec.CLIP_model, rec.CLIP_processor = object(), None
    rec.extract_text_between_tags = CM.CrossModalMixin.extract_text_between_tags.__get__(rec)
    rec.mean_std = (torch.zeros(3, 1, 1, dtype=D), torch.ones(3, 1, 1, dtype=D))
    off = _pair(rec, x0, t0, true)
    n_off = dict(clip_stubs); clip_stubs.update(img=0, txt=0)
    rec.config["clip_cache"] = True
    on = _pair(rec, x0, t0, true)
    for (la, ga), (lb, gb) in zip(off, on):
        assert torch.equal(la, lb) and torch.equal(ga, gb)
    assert n_off == {"img": 2, "txt": 2}                                    # off: both closures embed both
    assert clip_stubs == {"img": 1, "txt": 1}                               # on: once each for the pair
    assert rec._clip_cache.hits == {"text": 1, "image": 1}

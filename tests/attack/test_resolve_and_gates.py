"""T3 resolvers and T4 gates (docs/PHASE1_REFACTOR_PLAN.md §1.4-1.5, §4).

T3a  the legacy rules are copied exactly (the table every resolver is checked against)
T3b  resolvers return the victim's value when it equals the legacy rule
T3c  resolvers keep the LEGACY value (and warn with the ledger id) when they disagree — Phase 1 changes no number
T4   each gate passes on a valid case and fails with a message naming the offender

Uses tiny real FedCola embedding modules (embed_dim 8) instead of full victims: fast, same classes.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from src.attack.gates import (assert_batch_size_one, assert_generator_geometry, assert_subsets_nonempty,
                              assert_victim_input_size)
from src.models.resolve import (legacy_patch_size, legacy_txt_shape, resolve_patch_size, resolve_txt_shape)

LOG = logging.getLogger("test")


def _victim(img: str | None = "vit", text_len: int | None = 10, embed_dim: int = 8, patch: int = 16):
    import torch.nn as nn
    from FedCola.src.models.mome import ImageEmbedding, TextEmbedding

    class Victim(nn.Module):
        pass

    v = Victim()
    embs = []
    if img == "vit":
        embs.append(ImageEmbedding(img_size=224, patch_size=patch, in_chans=3, embed_dim=embed_dim, drop_rate=0.0))
    elif img == "resnet":
        embs.append(nn.Linear(2, 2))            # stands in for ResNetEmbedding / FullResNetBackbone: no .embed
    else:
        embs.append(None)
    embs.append(TextEmbedding(vocab_size=50, num_features=embed_dim, max_text_len=text_len, drop_path_rate=0.0)
                if text_len else None)
    v.embeddings = nn.ModuleList([e for e in embs if e is not None])
    v.embed_dim = embed_dim
    return v


@pytest.mark.parametrize("name,expected", [
    ("mome_small_patch16_depth6", (16, False)), ("mome_small_patch16", (16, False)),
    ("mome_small_patch8", (8, False)), ("mome_small_patch32", (32, False)),
    ("mome_resnet18_full", (8, False)),       # B08: '8' in 'resnet18'
    ("mome_resnet50_full", (16, True)),
])
def test_t3a_legacy_patch_rule(name, expected):
    assert legacy_patch_size(name) == expected


@pytest.mark.parametrize("dataset,expected", [("CIFAR100_MM", (10, 384)), ("CIFAR100", (10, 384)),
                                              ("Coco", (20, 384)), ("Flickr30k_img", (20, 384))])
def test_t3a_legacy_txt_rule(dataset, expected):
    assert legacy_txt_shape(dataset) == expected


def test_t3b_patch_size_from_victim():
    assert resolve_patch_size(_victim(patch=16), "mome_small_patch16_depth6", LOG) == 16


def test_t3c_patch_size_mismatch_keeps_legacy(caplog):
    with caplog.at_level(logging.WARNING):
        assert resolve_patch_size(_victim(patch=32), "mome_small_patch16", LOG) == 16
    assert "B08" in caplog.text


def test_t3c_resnet_keeps_legacy_name_rule(caplog):
    with caplog.at_level(logging.WARNING):
        assert resolve_patch_size(_victim(img="resnet"), "mome_resnet18_full", LOG) == 8
    assert "B08" in caplog.text


def test_t3b_txt_shape_from_victim():
    v = _victim(text_len=10, embed_dim=384)
    assert resolve_txt_shape(v, 10, "CIFAR100_MM", LOG) == (10, 384)


def test_t3c_txt_shape_mismatch_keeps_legacy(caplog):
    v = _victim(text_len=40, embed_dim=384)          # --seq_len 40 on a CIFAR run: legacy says 10
    with caplog.at_level(logging.WARNING):
        assert resolve_txt_shape(v, 40, "CIFAR100_MM", LOG) == (10, 384)
    assert "B24" in caplog.text


def test_t3b_txt_shape_no_text_path_is_legacy():
    assert resolve_txt_shape(_victim(text_len=None), 40, "Coco_img", LOG) == (20, 384)


def test_t4_batch_gate():
    assert_batch_size_one({"num_images": 1, "CLIP_fused_loss": 0.01}, LOG)
    with pytest.raises(ValueError, match="CLIP_fused_loss"):
        assert_batch_size_one({"num_images": 2, "CLIP_fused_loss": 0.01}, LOG)


def test_t4_subset_gate(monkeypatch):
    import src.attack.gates as gates
    monkeypatch.setattr(gates, "select_indices_fedcola", lambda model, select: [] if "img_blocks" in select
                        and len(select) == 1 else [0, 1])
    cfg = {"optim": "joint", "img_indices": "fedcola_img_block_img_emb", "txt_indices": "fedcola_txt_block"}
    assert_subsets_nonempty(object(), cfg, "joint", LOG)
    with pytest.raises(RuntimeError, match="img_indices='fedcola_img_block'"):
        assert_subsets_nonempty(object(), {**cfg, "img_indices": "fedcola_img_block"}, "joint", LOG)


def _biggan(layers=13, z=128, cls=1000):
    return SimpleNamespace(generator=SimpleNamespace(layers=[None] * layers),
                           config=SimpleNamespace(z_dim=z, num_classes=cls))


def test_t4_generator_gate():
    cfg = {"generative_model": "BigGAN", "gifd": True, "start_layer": 0, "end_layer": 13,
           "steps": [2] * 13, "lr_io": [0.1] * 13}
    assert_generator_geometry(_biggan(), cfg, LOG)
    with pytest.raises(RuntimeError, match="len\\(steps\\)=12"):
        assert_generator_geometry(_biggan(), {**cfg, "steps": [2] * 12}, LOG)
    assert_generator_geometry(_biggan(z=120, cls=10), cfg, LOG)        # 6h: geometry is read from G.config
    with pytest.raises(RuntimeError, match="z_dim=None"):
        assert_generator_geometry(_biggan(z=None), cfg, LOG)
    assert_generator_geometry(None, {"generative_model": ""}, LOG)        # GAN-free: nothing to check


def test_t4_input_size_gate():
    v = _victim()
    assert_victim_input_size(v, (3, 224, 224), LOG)
    with pytest.raises(RuntimeError, match="VICTIM-INPUT-SIZE"):
        assert_victim_input_size(v, (3, 256, 256), LOG)

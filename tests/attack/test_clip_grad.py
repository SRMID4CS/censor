"""B01: the CLIP cross-modal term passes a gradient to the image and to the text (`CLIP_grad_mode`, default full).

T-B01a  the torch preprocessing equals CLIPImageProcessor's pixel values (224² input: identity resize / crop)
T-B01b  ... and gives the same embedding for a non-224 input (bicubic resize path; PIL vs torch tolerance)
T-B01c  the differentiable embeddings equal the legacy `compute_clip_embeddings` up to its uint8 truncation
T-B01d  legacy mode keeps the bug pinned: the legacy embeddings carry no gradient
T-B01e  the new image embedding carries a non-zero gradient that matches a finite difference
T-B01f  the string-only text embedding carries no gradient (the text path is clip_text_embedding_st, T-B01i)
T-B01g  an unknown mode / bad Phase-2 switch is refused before a run starts (validate_legacy_cfg)
T-B01h  the token-embedding text tower equals CLIP's get_text_features (exact)
T-B01i  text straight-through: forward = exact CLIP embedding of the decoded caption, gradient reaches the caption
T-B01j  the soft surrogate tracks the exact embedding at a converged caption
T-B01k  CLIP_text_tau 'auto' = 1/sqrt(embedding dim)
T-B37   per-side lambda: a text-subset closure uses CLIP_lambda_txt ('same' = the term weight, legacy)

Needs the CLIP weights in the local HF cache (the golden runs G1-G3 already download them); skipped otherwise.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.attack.constants import CLIP_GRAD_MODES
from src.attack.cross_modal import (CrossModalMixin, clip_embeddings, clip_pixel_values, clip_text_embedding,
                                    clip_text_embedding_st, clip_text_features_from_token_embeds, clip_text_surrogate,
                                    resolve_text_tau)
from src.config.validate import validate_legacy_cfg

CLIP_ID = "openai/clip-vit-base-patch32"


@pytest.fixture(scope="module")
def clip():
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.CLIPModel.from_pretrained(CLIP_ID, local_files_only=True).eval()
        proc = transformers.AutoProcessor.from_pretrained(CLIP_ID, local_files_only=True)
    except OSError:
        pytest.skip(f"{CLIP_ID} not in the local HF cache")
    for p in model.parameters():                      # as GradientReconstructor.__init__ does
        p.requires_grad = False
    return model, proc


def _img(h=224, w=224, seed=0):
    """An image exactly representable in uint8: k/255."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randint(0, 256, (1, 3, h, w), generator=g)
    return k.double().div(255).float(), k[0].permute(1, 2, 0).numpy().astype(np.uint8)


def test_b01a_pixel_values_match_processor_224(clip):
    _, proc = clip
    x, u8 = _img()
    ref = proc(images=u8, return_tensors="pt")["pixel_values"]
    got = clip_pixel_values(x, proc.image_processor)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5), float((got - ref).abs().max())


def test_b01b_resize_path_close_to_processor(clip):
    model, proc = clip
    x, u8 = _img(96, 160, seed=1)
    ref = proc(images=u8, return_tensors="pt")["pixel_values"]
    got = clip_pixel_values(x, proc.image_processor)
    assert got.shape == ref.shape
    with torch.no_grad():
        e_ref = model.get_image_features(pixel_values=ref)
        e_got = model.get_image_features(pixel_values=got)
    assert torch.nn.functional.cosine_similarity(e_ref, e_got).item() > 0.99


def _legacy(model, proc):
    m = CrossModalMixin()
    m.CLIP_model, m.CLIP_processor, m.device = model, proc, "cpu"
    return m


def test_b01c_new_embeddings_equal_legacy(clip):
    model, proc = clip
    x, _ = _img(seed=2)
    x = (x + 0.5 / 255).clamp(0, 1)             # mid-bin: the legacy uint8 truncation then recovers k exactly
    text = "[CLS] a dog on the grass . [SEP]"
    leg = _legacy(model, proc)
    zi_l, zt_l = leg.compute_clip_embeddings(x, text)
    zi_n, zt_n = clip_embeddings(model, proc, x, leg.extract_text_between_tags(text), "cpu")
    assert torch.allclose(zt_n, zt_l, atol=1e-5)
    assert torch.nn.functional.cosine_similarity(zi_n, zi_l).item() > 0.999


def test_b01d_legacy_embeddings_have_no_gradient(clip):
    model, proc = clip
    x = torch.rand(1, 3, 224, 224, requires_grad=True)
    zi, zt = _legacy(model, proc).compute_clip_embeddings(x, "[CLS] a dog . [SEP]")
    assert not zi.requires_grad and not zt.requires_grad


def test_b01e_image_gradient_matches_finite_difference(clip):
    model, proc = clip
    torch.manual_seed(0)
    x32 = (torch.rand(1, 3, 224, 224) * 0.8 + 0.1).requires_grad_(True)
    zi, zt = clip_embeddings(model, proc, x32, "a dog on the grass", "cpu")   # the function under test (float32)
    (g32,) = torch.autograd.grad(1 - (zi * zt).sum(), x32)
    assert g32.abs().sum() > 0
    # finite-difference check of the same image branch in float64 (transformers' text branch cannot run in float64;
    # the text embedding is a constant here anyway)
    x = x32.detach().double().requires_grad_(True)
    zt64 = zt.double()
    m = model.double()
    try:
        def f(img):
            z = m.get_image_features(pixel_values=clip_pixel_values(img, proc.image_processor))
            return 1 - ((z / z.norm(dim=-1, keepdim=True)) * zt64).sum()
        (g,) = torch.autograd.grad(f(x), x)
        v = torch.randn_like(x)
        v /= v.norm()
        eps = 1e-4
        with torch.no_grad():
            fd = (f(x + eps * v) - f(x - eps * v)) / (2 * eps)
        an = (g * v).sum()
        assert torch.isclose(an, fd, rtol=1e-3, atol=1e-8), (float(an), float(fd))
        assert torch.nn.functional.cosine_similarity(g.flatten().float(), g32.flatten(), dim=0) > 0.99
    finally:
        model.float()


def test_b01f_text_embedding_is_constant(clip):
    model, proc = clip
    x = torch.rand(1, 3, 224, 224, requires_grad=True)
    zi, zt = clip_embeddings(model, proc, x, "a dog", "cpu")
    assert zi.requires_grad and not zt.requires_grad


@pytest.fixture(scope="module")
def bert():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased not in the local HF cache")


def _dummy_caption(bert, caption, noise, seed=0):
    """A random victim word table (the victim text path is randomly initialised) and a dummy caption near `caption`."""
    g = torch.Generator().manual_seed(seed)
    table = torch.randn(len(bert), 384, generator=g) * 0.02
    ids = bert(caption, padding="max_length", max_length=12, truncation=True)["input_ids"]
    x = table[ids] + noise * 0.02 * torch.randn(len(ids), 384, generator=g)
    dec = bert.convert_tokens_to_string(bert.convert_ids_to_tokens(
        (torch.nn.functional.normalize(x, dim=1) @ torch.nn.functional.normalize(table, dim=1).T).argmax(1).tolist()))
    return table, x.requires_grad_(True), dec


def test_b01h_token_embeds_path_equals_get_text_features(clip):
    """The surrogate's text tower = CLIP's own forward when fed CLIP's own token embeddings."""
    model, proc = clip
    ids = proc.tokenizer("a dog on the grass", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        a = clip_text_features_from_token_embeds(model, model.text_model.embeddings.token_embedding(ids))
        b = model.get_text_features(input_ids=ids)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())


def test_b01i_text_straight_through_forward_exact_and_gradient(clip, bert):
    """Forward value = the exact CLIP embedding of the decoded caption; the dummy caption receives a gradient."""
    model, proc = clip
    table, x, dec = _dummy_caption(bert, "a sea in the image .", noise=1.0)
    text = _legacy(model, proc).extract_text_between_tags(dec)
    z = clip_text_embedding_st(model, proc, text, x, table, bert, "auto", "cpu")
    assert torch.allclose(z, clip_text_embedding(model, proc, text, "cpu"))
    target = torch.nn.functional.normalize(torch.randn(1, z.shape[1], generator=torch.Generator().manual_seed(1)), dim=-1)
    (g,) = torch.autograd.grad((z * target).sum(), x)
    assert g.abs().sum() > 0


@pytest.mark.parametrize("caption", ["a sea in the image .", "a man on a bicycle riding next to a train"])
def test_b01j_surrogate_tracks_the_exact_embedding(clip, bert, caption):
    """At a converged caption the soft surrogate is close to the exact CLIP embedding (measured 0.84-0.98)."""
    model, proc = clip
    table, x, dec = _dummy_caption(bert, caption, noise=0.0)
    text = _legacy(model, proc).extract_text_between_tags(dec)
    with torch.no_grad():
        z_soft = clip_text_surrogate(model, proc, x, table, bert, "auto", "cpu")
        z_exact = clip_text_embedding(model, proc, text, "cpu")
    assert float((z_soft * z_exact).sum()) > 0.8


def test_b01k_text_tau_auto_is_inverse_sqrt_dim():
    assert resolve_text_tau("auto", 384) == pytest.approx(384 ** -0.5)
    assert resolve_text_tau(0.2, 384) == 0.2


@pytest.mark.parametrize("hw,out", [((256, 256), (224, 224)), ((64, 48), (32, 32)), ((224, 224), (224, 224))])
def test_b33_area_resize_matmul_equals_interpolate(hw, out):
    """GIFD's deterministic area resize (src/attack/resize.py) = F.interpolate(mode='area'), values and gradients."""
    from src.attack.resize import area_resize
    x = torch.randn(1, 3, *hw, dtype=torch.float64, requires_grad=True)
    a = area_resize(x, out)                                  # CPU: the F.interpolate path
    b = area_resize(x, out, force_matmul=True)
    assert torch.allclose(a, b, atol=1e-12)
    w = torch.randn_like(a)
    (ga,) = torch.autograd.grad((a * w).sum(), x)
    (gb,) = torch.autograd.grad((b * w).sum(), x)
    assert torch.allclose(ga, gb, atol=1e-12)


def test_b01g_unknown_mode_refused():
    base = {"optim": "joint", "img_recon_method": "GAN_free"}
    for mode in CLIP_GRAD_MODES:
        validate_legacy_cfg({**base, "CLIP_grad_mode": mode})
    validate_legacy_cfg(dict(base))                        # absent = legacy
    with pytest.raises(ValueError, match="CLIP_grad_mode"):
        validate_legacy_cfg({**base, "CLIP_grad_mode": "imag"})
    for bad in ({"CLIP_text_tau": 0}, {"CLIP_text_tau": "a"}, {"joint_shared_recon": "false"}, {"deterministic": 1},
                {"CLIP_lambda_txt": -0.1}, {"CLIP_lambda_txt": "0.01"}, {"CLIP_lambda_txt": True}):
        with pytest.raises(ValueError):
            validate_legacy_cfg({**base, **bad})
    for ok in ("same", 0, 0.01):
        validate_legacy_cfg({**base, "CLIP_lambda_txt": ok})


def test_b37_clip_side_weight():
    """Image-subset closures keep the term weight; text-subset closures use CLIP_lambda_txt unless it is 'same'."""
    from src.attack.closure import clip_side_weight
    cfg = {"CLIP_lambda_txt": 0.01}
    assert clip_side_weight(cfg, "fedcola_img_block_img_emb", 0.1) == 0.1
    assert clip_side_weight(cfg, "fedcola_txt_block_txt_emb", 0.1) == 0.01
    assert clip_side_weight({"CLIP_lambda_txt": "same"}, "fedcola_txt_block_txt_emb", 0.1) == 0.1
    assert clip_side_weight({}, "fedcola_txt_block_txt_emb", 0.1) == 0.1   # key absent = legacy

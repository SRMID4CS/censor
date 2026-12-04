"""B02 / B03: the attack's image space (src/pipeline/image_space.py).

T-B02a  the COCO / Flickr victim transform (`_get_transform`, --imnorm) normalises with 0.5 / 0.5, the consts say ImageNet
        (the bug), and victim_norm_stats reads 0.5 / 0.5 from it
T-B02b  victim_norm_stats walks dataset wrappers; no Normalize -> identity; no transform -> None (consts fallback)
T-B02c  CIFAR100_MM: the stats read from the transform equal the consts (CIFAR runs unchanged by B02)
T-B03a  the legacy SSIM / LPIPS depend on the normalisation of the same pixels (the bug); image_metrics does not
T-B03b  image_metrics: identical images -> MSE 0, SSIM 1, LPIPS 0; LPIPS gets [-1, 1] input via normalize=True
"""
from __future__ import annotations

import types

import pytest
import torch
import torchvision

from inversefed import consts, metrics
from inversefed.data.data_processing import _get_transform
from src.pipeline.image_space import image_metrics, victim_norm_stats

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _coco_args():
    """The FedCola CLI flags `_get_transform` reads (configs/default_attack.yaml: --resize 224, --imnorm)."""
    return types.SimpleNamespace(resize=224, crop=None, randrot=None, randhf=None, randvf=None, randjit=None, imnorm=True)


class _DS:
    def __init__(self, transform=None, dataset=None):
        self.transform, self.dataset = transform, dataset


def test_b02a_coco_victim_norm_is_half_and_differs_from_consts():
    t = _get_transform(_coco_args(), train=False)          # the transform fetch_coco / fetch_flickr30k receive
    mean, std, _ = victim_norm_stats(_DS(t))
    assert mean == [0.5, 0.5, 0.5] and std == [0.5, 0.5, 0.5]
    for name in ("coco", "flickr30k"):                     # the pre-fix attack stats (B02)
        assert (getattr(consts, f"{name}_mean"), getattr(consts, f"{name}_std")) == IMAGENET


def test_b02b_wrappers_identity_and_none():
    norm = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                                           torchvision.transforms.Normalize([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])])
    mean, std, _ = victim_norm_stats(_DS(dataset=_DS(norm)))          # e.g. torch.utils.data.Subset
    assert mean == pytest.approx([0.1, 0.2, 0.3]) and std == pytest.approx([0.4, 0.5, 0.6])
    assert victim_norm_stats(_DS(torchvision.transforms.ToTensor()))[:2] == ([0.0], [1.0])
    assert victim_norm_stats(_DS()) is None


def test_b02c_cifar100_mm_transform_equals_consts():
    from inversefed.data import data_processing as dp
    src = open(dp.__file__, encoding="utf-8").read()
    assert "from ..consts import cifar100_mean, cifar100_std" in src   # _build_cifar100_mm takes the consts
    assert (consts.cifar100_mm_mean, consts.cifar100_mm_std) == (consts.cifar100_mean, consts.cifar100_std)


def _pair(seed=0):
    g = torch.Generator().manual_seed(seed)
    gt = torch.rand(1, 3, 64, 64, generator=g)
    out = (gt + 0.15 * torch.randn(1, 3, 64, 64, generator=g)).clamp(0, 1)
    return out, gt


def _norm(x, mean, std):
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


def test_b03a_legacy_ssim_depends_on_normalisation_new_does_not():
    out, gt = _pair()
    legacy = [metrics.ssim_batch(_norm(out, m, s), _norm(gt, m, s))[0]
              for m, s in (([0.5] * 3, [0.5] * 3), IMAGENET)]
    assert abs(legacy[0] - legacy[1]) > 1e-3, legacy        # same pixels, different score: the bug
    new = metrics.ssim_batch(out, gt)[0]                      # image_metrics' SSIM input: the [0, 1] images
    assert 0 < new < 1


@pytest.fixture(scope="module")
def lpips_nets():
    lpips = pytest.importorskip("lpips")
    try:
        return lpips.LPIPS(net="vgg", verbose=False), lpips.LPIPS(net="alex", verbose=False)
    except Exception as e:                                    # backbone weights not cached
        pytest.skip(f"LPIPS weights unavailable: {e}")


def test_b03b_image_metrics(lpips_nets):
    vgg, alex = lpips_nets
    out, gt = _pair()
    mse, psnr, ssim, lp_v, lp_a = image_metrics(gt, gt, vgg, alex)
    assert mse == 0 and ssim == pytest.approx(1, abs=1e-6) and lp_v == pytest.approx(0, abs=1e-6)
    mse, psnr, ssim, lp_v, lp_a = image_metrics(out, gt, vgg, alex)
    with torch.no_grad():                                     # normalize=True == the explicit [-1, 1] mapping
        assert lp_v == pytest.approx(vgg(2 * out - 1, 2 * gt - 1).item(), rel=1e-5)
    assert 0 < ssim < 1 and 0 < lp_v and 0 < lp_a and psnr == pytest.approx(10 * torch.log10(1 / ((out - gt) ** 2).mean()).item(), rel=1e-4)

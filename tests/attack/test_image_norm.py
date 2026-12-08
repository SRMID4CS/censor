"""B12: the `image_norm` / `group_lazy` divisor is the H*W of the image actually optimised, not a dataset-name lookup.

T-B12a  image_area: fixed -> H*W of the tensor (any dataset key, including one missing from imsize_dict);
        legacy (`image_norm_from_input: false`) -> imsize_dict[dataset]**2, i.e. 32**2 for the 224x224 CIFAR100 client
T-B12b  the old weight mismatch: a 224x224 image under key CIFAR100 had a 49x larger term than under CIFAR100_MM
        (legacy); with the fix both give the same term
T-B12c  ClosureMixin._image_area = image_area and logs one [B12] line per reconstructor
T-B12d  the switch is a boolean (validate) and on by default
"""
from __future__ import annotations

import logging
import types

import pytest
import torch

from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack.closure import ClosureMixin, image_area
from src.attack.constants import LEGACY_PINS, imsize_dict
from src.config import validate_legacy_cfg

X224 = torch.zeros(1, 3, 224, 224)


@pytest.mark.parametrize("dataset", ["CIFAR100", "CIFAR100_MM", "Coco", "Flickr30k", "NotInTable"])
def test_b12a_divisor_is_input_area(dataset):
    assert image_area({"dataset": dataset}, X224) == 224 * 224
    assert image_area({"dataset": dataset, "image_norm_from_input": True}, torch.zeros(2, 3, 32, 48)) == 32 * 48


def test_b12a_legacy_divisor_is_dataset_key():
    assert image_area({"dataset": "CIFAR100", "image_norm_from_input": False}, X224) == 32 ** 2
    assert image_area({"dataset": "Coco", "image_norm_from_input": False}, X224) == imsize_dict["Coco"] ** 2
    with pytest.raises(KeyError):
        image_area({"dataset": "NotInTable", "image_norm_from_input": False}, X224)


def test_b12b_same_image_same_term_with_fix():
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    term = {k: torch.norm(x, 2) / image_area({"dataset": k, "image_norm_from_input": legacy}, x)
            for legacy in (False,) for k in ("CIFAR100", "CIFAR100_MM")}
    assert torch.isclose(term["CIFAR100"] / term["CIFAR100_MM"], torch.tensor(49.0))
    fixed = [torch.norm(x, 2) / image_area({"dataset": k}, x) for k in ("CIFAR100", "CIFAR100_MM")]
    assert fixed[0] == fixed[1]


def test_b12c_mixin_method_and_single_log(caplog):
    obj = types.SimpleNamespace(config={"dataset": "CIFAR100"})
    with caplog.at_level(logging.INFO, logger="inversefed.reconstruction_algorithms"):
        assert ClosureMixin._image_area(obj, X224) == 224 * 224
        assert ClosureMixin._image_area(obj, X224) == 224 * 224
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[B12]")]
    assert len(lines) == 1 and "50176" in lines[0] and "1024" in lines[0]


def test_b12d_switch():
    assert DEFAULT_CONFIG["image_norm_from_input"] is True
    assert LEGACY_PINS["image_norm_from_input"] is False
    validate_legacy_cfg({"optim": "GAN_free", "image_norm_from_input": False})
    with pytest.raises(ValueError):
        validate_legacy_cfg({"optim": "GAN_free", "image_norm_from_input": "false"})

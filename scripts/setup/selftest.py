"""~30 s self-test of a machine's env (prep_experiments B1): imports, GPU arch in the torch build, a d6 victim
forward + gradient-matching double backward, LPIPS (VGG / Alex), CLIP, BigGAN, BERT tokenizer, BLEU / ROUGE.

    python scripts/setup/selftest.py            # uses the current HF_HOME / TORCH_HOME / CENSOR_BIGGAN_DIR
    python scripts/setup/selftest.py --no-gpu   # a login node without a GPU (victim check on CPU)
    source scripts/setup/env.sh && python scripts/setup/selftest.py   # offline, from $CENSOR_ASSETS

Prints one PASS / FAIL line per check; exit code 1 if any check fails.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
RESULTS: list[tuple[str, bool, str]] = []
NO_GPU = "--no-gpu" in sys.argv          # login nodes (no GPU): skip the GPU check, run the victim check on CPU
DEV = "cpu" if NO_GPU else "cuda"


def check(name):
    def deco(fn):
        t = time.time()
        try:
            msg = fn() or ""
            RESULTS.append((name, True, f"{msg} ({time.time() - t:.1f}s)"))
        except Exception as e:  # noqa: BLE001 — a self-test reports every failure
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn
    return deco


@check("imports")
def _imports():
    import hydra, lpips, omegaconf, pandas, scipy, timm, torch, torchmultimodal, torchvision, transformers  # noqa: F401
    return f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, timm {timm.__version__}"


@check("gpu-arch")
def _gpu():
    import torch
    if NO_GPU:
        return "SKIPPED (--no-gpu): run this self-test on a GPU node too (srun, see scripts/setup/cluster_checks.sh)"
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    major, minor = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    sm = f"sm_{major}{minor}"
    ok = sm in archs or any(a.startswith(f"sm_{major}") and int(a[3:]) <= major * 10 + minor for a in archs
                            if a.startswith("sm_") and a[3:].isdigit())
    if not ok:
        raise RuntimeError(f"{torch.cuda.get_device_name(0)} is {sm}; this torch build has {archs}: MACHINE UNSUPPORTED")
    x = torch.randn(256, 256, device="cuda")
    (x @ x).sum().item()
    return f"{torch.cuda.get_device_name(0)} {sm}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB"


@check("victim-d6")
def _victim():
    import torch
    from src.config import compose_attack, to_legacy
    from src.pipeline.attack_run import parse_args
    import inversefed
    import FedCola.src.models.mome  # noqa: F401  registers mome_*
    flat, argv = to_legacy(compose_attack(overrides=["model=fedcola_d6", "targets=coco_mm", "attack=cwsf"]))
    args = parse_args(["--config", "unused", *argv])
    m, _ = inversefed.construct_model("FedCola_IMG_TXT", num_classes=100, seed=0, args=args)
    m = m.to(DEV)
    x = torch.randn(1, 3, 224, 224, device=DEV, requires_grad=True)
    t = torch.randn(1, args.seq_len, 384, device=DEV, requires_grad=True)
    o = m([x, t], feat_out=True)
    loss = torch.nn.functional.cosine_embedding_loss(o[0], o[1], torch.ones(1, device=DEV))
    gs = torch.autograd.grad(loss, list(m.parameters()), create_graph=True, allow_unused=True)
    sum((g ** 2).sum() for g in gs if g is not None).backward()
    if not torch.isfinite(x.grad).all():
        raise RuntimeError("non-finite double-backward gradient")
    return f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M params, pretrained={args.pretrained}, on {DEV}"


@check("lpips")
def _lpips():
    import lpips, torch
    a, b = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    v = lpips.LPIPS(net="vgg", verbose=False)(a, b, normalize=True).item()
    al = lpips.LPIPS(net="alex", verbose=False)(a, b, normalize=True).item()
    return f"vgg {v:.3f} alex {al:.3f}"


@check("clip")
def _clip():
    from transformers import AutoProcessor, CLIPModel
    CLIPModel.from_pretrained("openai/clip-vit-base-patch32"); AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return "openai/clip-vit-base-patch32"


@check("bert-tokenizer")
def _bert():
    from transformers import BertTokenizer
    tok = BertTokenizer.from_pretrained("bert-base-uncased", do_lower_case=True)
    return f"vocab {tok.vocab_size}"


@check("biggan")
def _biggan():
    from inversefed import porting
    porting.load_decoder_biggan_io({})
    return f"CENSOR_BIGGAN_DIR={os.environ.get('CENSOR_BIGGAN_DIR', '(unset: ./models/ cache)')}"


@check("bleu-rouge")
def _text():
    import evaluate
    b = evaluate.load("bleu").compute(predictions=["a man on a bike"], references=[["a man on a bike"]])["bleu"]
    r = evaluate.load("rouge").compute(predictions=["a man on a bike"], references=["a man on a bike"])["rouge1"]
    return f"bleu {b:.2f} rouge1 {r:.2f}"


if __name__ == "__main__":
    offline = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME", "TORCH_HOME")}
    print(f"[selftest] env: {offline}")
    for name, ok, msg in RESULTS:
        print(f"[selftest] {'PASS' if ok else 'FAIL'} {name:15s} {msg}")
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"[selftest] {'ALL PASS' if not bad else 'FAILED: ' + ', '.join(bad)}")
    sys.exit(1 if bad else 0)

"""Trained victims (F11, X15): load a stand-in-trained FedCola checkpoint BEFORE the true gradient is taken.

Flat key `victim_state` (absent = 'untrained', the paper's setting: ImageNet-pretrained image path, random text path
from `set_seed`; B13 / D5). 'partial' / 'converged' load
    $CENSOR_ASSETS/victims/<model_name>/<dataset>/<state>.pt        (+ <state>.json: recipe, epochs, sha256)
written by scripts/train/train_victim.py on the machine that runs the cells. The run key holds `victim_state` (the
path is not a key input, like every path); the file's sha256 goes into runtime_report.json -> result.json `victim`, and
aggregate.py's V4 check (same true gradient per target across compared methods) catches mixed checkpoints in a cell.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

STATES = ("untrained", "partial", "converged")


def victim_dir(model_name: str, dataset: str, root: str | os.PathLike | None = None) -> Path:
    root = root or os.environ.get("CENSOR_ASSETS")
    if not root:
        raise RuntimeError("victim checkpoints live under $CENSOR_ASSETS/victims: set CENSOR_ASSETS")
    return Path(os.path.expanduser(str(root))) / "victims" / model_name / dataset


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_victim_state(model, config: dict[str, Any], model_name: str, logger, root=None) -> dict[str, Any]:
    """Load the checkpoint named by `victim_state` into `model` (strict); return the record for runtime_report."""
    import torch
    state = config.get("victim_state", "untrained")
    if state not in STATES:
        raise ValueError(f"victim_state={state!r} is not one of {STATES} (F11)")
    if state == "untrained":
        return {"state": "untrained"}
    d = victim_dir(model_name, config["dataset"], root)
    path = d / f"{state}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"victim_state={state}: {path} does not exist. Train it on this machine first: "
                                f"python scripts/train/train_victim.py --dataset <coco|flickr> (docs/AWS_G6_RUNBOOK.md)")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    device = next(model.parameters()).device
    model.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
    sha = sha256_file(path)
    meta_path = d / f"{state}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    rec = {"state": state, "sha256": sha, "path": str(path), "epochs": meta.get("epochs"),
           "val_loss": meta.get("val_loss"), "recipe": meta.get("recipe")}
    logger.info(f"[victim] loaded {state} checkpoint {path} (sha256 {sha[:16]}, epochs {rec['epochs']}, "
                f"val loss {rec['val_loss']}) before the true gradient (F11)")
    return rec

"""Stand-in training of a FedCola victim for X15 (F11; owner 2026-12-16): contrastive, central, on FedCola's train split.

    python scripts/train/train_victim.py --dataset coco          # -> $CENSOR_ASSETS/victims/<model_name>/Coco/
    python scripts/train/train_victim.py --dataset flickr --model fedcola_d6 --max-epochs 20 --patience 2
    python scripts/train/train_victim.py --dataset coco --limit 512 --max-epochs 2 --out /tmp/v   # smoke test

What it trains: the victim the attack builds (same Hydra compose, construct_model, seed `--seed` = the jobs' set_seed),
starting from the paper's untrained state (ImageNet image path, random text path), on the image-caption pairs of
FedCola's train split as the attack's own loader defines it (COCO: the first --reduce_samples = 50 000 caption ids of
coco_train_ids.npy; Flickr30k: train.csv, 50 000 captions of 10 000 images). Images: scripts/fetch_train_data.py.
Objective: symmetric InfoNCE over the batch on the victim's normalised CLS features (FedCola's retrieval head), fixed
temperature --tau. NOT the attack's per-pair cosine loss: without negatives it has a trivial (collapsed) minimum.
The attacked client gradient keeps the per-pair cosine loss (the paper's threat model).

States: `partial` = after epoch 1; `converged` = the epoch with the lowest validation loss once it has not improved for
--patience epochs (or --max-epochs). Validation = the last --val-frac of the split's indices (held out from training;
Flickr: whole images, its rows are grouped by image; COCO: caption ids, so an image can sit on both sides — the
validation loss only picks the stop epoch). Each state: <state>.pt ({"model": state_dict}) + <state>.json (recipe,
epochs, losses, sha256, the untrained state's sha256, data counts, commit, GPU). Run once per dataset, on the machine
that runs that dataset's X15 cells.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "exp"))

TARGETS = {"coco": "coco_mm", "flickr": "flickr30k_mm"}


def state_sha(model) -> str:
    """sha256 of the state_dict as torch.save writes it (the identity of a set of weights)."""
    import torch
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def build(dataset: str, model_cfg: str, seed: int):
    """(model, train dataset, flat config, args) exactly as the attack's run loop builds them (src/pipeline/attack_run)."""
    import torch
    import common
    import inversefed
    from src.pipeline import attack_run
    paths = os.environ.get("CENSOR_PATHS_PRESET", "cluster")
    flat, argv, _variant = common.resolve([f"paths={paths}", f"model={model_cfg}", f"targets={TARGETS[dataset]}",
                                           "attack=ig", "attack.budget.img_max_iterations=1",   # attack unused:
                                           "attack.budget.txt_max_iterations=1",                # model + data only
                                           f"attack.flat.set_seed={seed}"])
    args = attack_run.parse_args(["--config", "unused.yml", *argv])
    defs = inversefed.training_strategy("conservative")
    _loss, trainloader, _valid = inversefed.construct_dataloaders(flat["dataset"], defs, data_path=flat["data_path"],
                                                                  args=args)
    torch.manual_seed(seed)
    model, model_seed = inversefed.construct_model(flat["model"], num_classes=attack_run.nclass_dict[flat["dataset"]],
                                                   num_channels=3, seed=seed, args=args)
    return model, trainloader.dataset, flat, args, model_seed


def info_nce(z_img, z_txt, tau: float):
    import torch
    import torch.nn.functional as F
    logits = z_img @ z_txt.t() / tau
    y = torch.arange(len(z_img), device=z_img.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2, (logits.argmax(1) == y).float().mean()


def evaluate(model, loader, tau, device, amp):
    import torch
    model.eval()
    tot, acc, n = 0.0, 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for img, ids in loader:
            z_img, z_txt = model([img.to(device, non_blocking=True), ids.to(device, non_blocking=True)], feat_out=True)
            loss, a = info_nce(z_img.float(), z_txt.float(), tau)
            tot += loss.item() * len(img); acc += a.item() * len(img); n += len(img)
    model.train()
    return tot / max(n, 1), acc / max(n, 1)


def save_state(model, out: Path, state: str, meta: dict) -> dict:
    import torch
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{state}.pt.tmp"
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tmp)
    os.replace(tmp, out / f"{state}.pt")
    from src.models.victim_state import sha256_file
    meta = {**meta, "state": state, "sha256": sha256_file(out / f"{state}.pt")}
    (out / f"{state}.json").write_text(json.dumps(meta, indent=1))
    print(f"[train] wrote {out / (state + '.pt')} (sha256 {meta['sha256'][:16]}, epoch {meta['epochs']})", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(TARGETS))
    ap.add_argument("--model", default="fedcola_d6", help="configs/model/<name>.yaml")
    ap.add_argument("--seed", type=int, default=0, help="the X15 jobs' set_seed (victim init + data order)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--warmup", type=int, default=200, help="linear lr warm-up steps")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N pairs (smoke tests)")
    ap.add_argument("--no-amp", action="store_true", help="fp32 instead of bf16 autocast")
    ap.add_argument("--out", default="", help="default $CENSOR_ASSETS/victims/<model_name>/<dataset>")
    a = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Subset
    from src.models.victim_state import victim_dir

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    model, ds, flat, args, model_seed = build(a.dataset, a.model, a.seed)
    out = Path(a.out) if a.out else victim_dir(args.model_name, flat["dataset"])
    model.to(device).train()
    init_sha = state_sha(model)

    n = len(ds) if not a.limit else min(a.limit, len(ds))
    n_val = max(a.batch, int(round(n * a.val_frac)))
    if a.dataset == "flickr":                                   # whole images on each side (5 rows per image)
        n_val = int(math.ceil(n_val / 5) * 5)
    train_idx, val_idx = list(range(n - n_val)), list(range(n - n_val, n))
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(Subset(ds, train_idx), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda", generator=g, persistent_workers=a.workers > 0)
    vl = DataLoader(Subset(ds, val_idx), batch_size=256, shuffle=False, num_workers=a.workers,
                    pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    recipe = {"objective": "symmetric InfoNCE on normalised CLS features", "tau": a.tau, "batch": a.batch, "lr": a.lr,
              "wd": a.wd, "warmup": a.warmup, "max_epochs": a.max_epochs, "patience": a.patience,
              "val_frac": a.val_frac, "amp_bf16": amp, "seed": a.seed, "model_cfg": a.model,
              "model_name": args.model_name, "pretrained": bool(getattr(args, "pretrained", False)),
              "dataset": flat["dataset"], "reduce_samples": getattr(args, "reduce_samples", None)}
    base = {"recipe": recipe, "init_sha256": init_sha, "model_seed": model_seed, "n_train": len(train_idx),
            "n_val": len(val_idx), "commit": commit, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    v0, r0 = evaluate(model, vl, a.tau, device, amp)
    print(f"[train] {flat['dataset']} {args.model_name}: {len(train_idx)} train / {len(val_idx)} val pairs, "
          f"untrained val loss {v0:.4f} (R@1 in-batch {r0:.3f}), init sha256 {init_sha[:16]}", flush=True)
    history = [{"epoch": 0, "val_loss": v0, "val_r1": r0}]
    best, best_epoch, step, bad = math.inf, 0, 0, 0
    for epoch in range(1, a.max_epochs + 1):
        t0, tot, cnt = time.time(), 0.0, 0
        for img, ids in tl:
            lr = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
            for gr in opt.param_groups:
                gr["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                z_img, z_txt = model([img.to(device, non_blocking=True), ids.to(device, non_blocking=True)],
                                     feat_out=True)
            loss, _acc = info_nce(z_img.float(), z_txt.float(), a.tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); cnt += 1; step += 1
        v, r1 = evaluate(model, vl, a.tau, device, amp)
        history.append({"epoch": epoch, "train_loss": tot / max(cnt, 1), "val_loss": v, "val_r1": r1,
                        "seconds": round(time.time() - t0, 1)})
        print(f"[train] epoch {epoch}: train {tot / max(cnt, 1):.4f}  val {v:.4f}  R@1 {r1:.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        meta = {**base, "epochs": epoch, "val_loss": v, "history": history}
        if epoch == 1:
            save_state(model, out, "partial", meta)
        if v < best - 1e-4:
            best, best_epoch, bad = v, epoch, 0
            save_state(model, out, "converged.candidate", meta)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[train] validation loss has not improved for {a.patience} epochs: stop", flush=True)
                break
    cand = out / "converged.candidate.pt"
    os.replace(cand, out / "converged.pt")
    meta = json.loads((out / "converged.candidate.json").read_text())
    (out / "converged.candidate.json").unlink()
    meta = {**meta, "state": "converged", "history": history, "best_epoch": best_epoch}
    (out / "converged.json").write_text(json.dumps(meta, indent=1))
    print(f"[train] converged = epoch {best_epoch} (val loss {best:.4f}); partial = epoch 1 -> {out}", flush=True)


if __name__ == "__main__":
    main()

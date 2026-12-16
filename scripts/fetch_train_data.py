"""Training images for the X15 stand-in victims (F11): exactly the pairs FedCola's own train split uses.

    python scripts/fetch_train_data.py --dataset coco       # COCO train2014 images of the first 50 000 caption ids
    python scripts/fetch_train_data.py --dataset flickr     # Flickr30k images of train.csv (10 000 images)
    python scripts/fetch_train_data.py --dataset coco --limit 512        # only the first 512 pairs (smoke test)

Same sources and helpers as scripts/fetch_data_subset.py (the eval subset): COCO images one by one from
images.cocodataset.org/train2014 (captions_train2014.json is already there from the eval fetch); Flickr30k images by
HTTP range reads from the Hugging Face zip (only the members needed). Files land where the loaders read them
(coco/all_images, flickr30k_images) next to the eval images, so nothing else changes. Resumable (an existing file of
the right size is skipped). Writes <root>/train_<dataset>_files.sha256 (one line per image) for the run record.
--reduce-samples must equal the attack's FedCola --reduce_samples (default 50000; COCO only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_data_subset as fds  # noqa: E402


def coco_files(root: Path, n: int) -> dict[str, str]:
    ann = json.loads((root / "coco" / "annotations" / "captions_train2014.json").read_text(encoding="utf-8"))
    anns = {a["id"]: a for a in ann["annotations"]}
    imgs = {im["id"]: im for im in ann["images"]}
    ids = np.load(root / "coco" / "coco_train_ids.npy")[:n]
    out = {}
    for t in ids:
        im = imgs[anns[int(t)]["image_id"]]
        out[im["file_name"]] = im.get("coco_url") or f"http://images.cocodataset.org/train2014/{im['file_name']}"
    return out


def flickr_files(root: Path, n: int) -> list[str]:
    import pandas as pd
    t = pd.read_csv(root / "train.csv", delimiter="|")         # same read as Flickr30kCap
    return list(dict.fromkeys(str(x) for x in t["image_name"][:n]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("CENSOR_DATA_ROOT") or "data"))
    ap.add_argument("--dataset", required=True, choices=("coco", "flickr"))
    ap.add_argument("--reduce-samples", type=int, default=50000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    n = min(a.limit, a.reduce_samples) if a.limit else a.reduce_samples
    s = fds.session(a.workers)
    if a.dataset == "coco":
        files = coco_files(root, n)
        dest = root / "coco" / "all_images"
        print(f"[train-data] coco: {len(files)} train2014 images for the first {n} caption ids -> {dest}")
        fds.parallel(lambda f: fds.download(s, files[f], dest / f), sorted(files), a.workers, "images")
        names = sorted(files)
    else:
        names = flickr_files(root, n)
        dest = root / "flickr30k_images"
        print(f"[train-data] flickr30k: {len(names)} images of train.csv[:{n}] -> {dest} (reading the zip index)")
        z = fds.RemoteZip(s, fds.FLICKR_ZIP)
        by_base = {Path(m).name: m for m in z.members if m.lower().endswith(".jpg")}
        absent = [f for f in names if f not in by_base]
        if absent:
            raise RuntimeError(f"{len(absent)} images not in {fds.FLICKR_ZIP}, e.g. {absent[:5]}")
        fds.parallel(lambda f: z.extract(by_base[f], dest / f), names, a.workers, "images")
    lines = [f"{hashlib.sha256((dest / f).read_bytes()).hexdigest()}  {dest.name}/{f}" for f in names]
    out = root / f"train_{a.dataset}_files.sha256"
    out.write_text("\n".join(lines) + "\n")
    print(f"[train-data] {len(names)} images present; checksums -> {out}")


if __name__ == "__main__":
    main()

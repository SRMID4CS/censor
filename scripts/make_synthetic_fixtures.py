"""Build tiny, deterministic, synthetic COCO-captions and Flickr30k fixtures.

Why this exists
---------------
The COCO / Flickr30k loaders (``FedCola/src/datasets/{coco,flickr30k}.py`` + ``_get_transform``) are a
different code path from CIFAR-100 (different normalisation, tokenisation length, file layout). The golden
baseline must exercise that path, but the real corpora are not available on the local machine
(owner decision D1, 2026-11-26: "fix without data"). These fixtures reproduce the **file layout and
schema** the loaders read — not the image statistics — so golden runs over them pin *code behaviour*,
never attack quality. Never report a number computed on these fixtures.

Layout produced under ``<out>/`` (pass ``<out>/`` with a trailing slash as ``--data_path``):

    coco/all_images/syn_coco_XXXX.png
    coco/annotations/captions_train2014.json, captions_val2014.json, instances_val2014.json
    coco/coco_train_ids.npy, coco/coco_test_ids.npy           # annotation ids, as the loader expects
    train.csv, test.csv                                        # Flickr30k, '|'-delimited, column ' comment'
    flickr30k_images/syn_flickr_XXXX.png
    MANIFEST.json                                              # seed, counts, sha256 of every file

Deterministic: same ``--seed`` → byte-identical files (verified by MANIFEST sha256s).

    python scripts/make_synthetic_fixtures.py --out golden/fixtures/data/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

COLOURS = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple"]
OBJECTS = ["circle", "square", "stripe", "cloud", "blob", "ring", "triangle", "dot"]
SCENES = ["on a grey background", "near the left edge", "in the middle of the image",
          "under a bright sky", "next to a dark shape", "on a wooden table"]
IMG_W, IMG_H = 320, 256          # non-square and != 224 so the Resize step is exercised


def _image(rng: np.random.Generator) -> Image.Image:
    """Smooth random colour field: a sum of a few anisotropic Gaussians (no external assets)."""
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float64)
    img = np.zeros((IMG_H, IMG_W, 3))
    for _ in range(4):
        cx, cy = rng.uniform(0, IMG_W), rng.uniform(0, IMG_H)
        sx, sy = rng.uniform(20, 120), rng.uniform(20, 120)
        colour = rng.uniform(0, 1, size=3)
        img += np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))[..., None] * colour
    img = img / img.max()
    return Image.fromarray((img * 255).round().astype(np.uint8), mode="RGB")


def _caption(rng: np.random.Generator) -> str:
    return (f"a {COLOURS[rng.integers(len(COLOURS))]} {OBJECTS[rng.integers(len(OBJECTS))]} "
            f"{SCENES[rng.integers(len(SCENES))]} .")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out: Path, seed: int, n_train: int, n_test: int) -> dict:
    rng = np.random.default_rng(seed)
    coco = out / "coco"
    (coco / "all_images").mkdir(parents=True, exist_ok=True)
    (coco / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "flickr30k_images").mkdir(parents=True, exist_ok=True)

    # ── COCO captions — one caption per image; ids are disjoint between splits ──
    def coco_split(n: int, img_id0: int, ann_id0: int) -> dict:
        images, anns = [], []
        for k in range(n):
            img_id, ann_id = img_id0 + k, ann_id0 + k
            name = f"syn_coco_{img_id:04d}.png"
            _image(rng).save(coco / "all_images" / name)
            images.append({"id": img_id, "file_name": name, "height": IMG_H, "width": IMG_W})
            anns.append({"id": ann_id, "image_id": img_id, "caption": _caption(rng)})
        return {"images": images, "annotations": anns}

    train, val = coco_split(n_train, 1000, 50000), coco_split(n_test, 2000, 60000)
    for name, split in (("captions_train2014.json", train), ("captions_val2014.json", val)):
        (coco / "annotations" / name).write_text(json.dumps(split, indent=1), encoding="utf-8")
    np.save(coco / "coco_train_ids.npy", np.array([a["id"] for a in train["annotations"]], dtype=np.int64))
    np.save(coco / "coco_test_ids.npy", np.array([a["id"] for a in val["annotations"]], dtype=np.int64))
    # Instance annotations are only read for the unimodal (img / txt) modality; one category per image.
    instances = {"annotations": [{"image_id": im["id"], "category_id": int(rng.integers(1, 91))}
                                 for im in train["images"] + val["images"]]}
    (coco / "annotations" / "instances_val2014.json").write_text(json.dumps(instances), encoding="utf-8")

    # ── Flickr30k — '|'-delimited CSV with the loader's exact column names ──
    def flickr_split(fname: str, n: int, id0: int) -> None:
        rows = ["image_name| comment_number| comment"]
        for k in range(n):
            name = f"syn_flickr_{id0 + k:04d}.png"
            _image(rng).save(out / "flickr30k_images" / name)
            rows.append(f"{name}| 0| {_caption(rng)}")
        (out / fname).write_text("\n".join(rows) + "\n", encoding="utf-8")

    flickr_split("train.csv", n_train, 0)
    flickr_split("test.csv", n_test, 5000)

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {
        "what": "SYNTHETIC fixture — schema/layout only; never report numbers computed on it",
        "generator": "scripts/make_synthetic_fixtures.py",
        "seed": seed, "n_train": n_train, "n_test": n_test, "image_size_wh": [IMG_W, IMG_H],
        "sha256": {str(p.relative_to(out)).replace("\\", "/"): _sha256(p) for p in files},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "golden" / "fixtures" / "data")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--n_train", type=int, default=24)
    ap.add_argument("--n_test", type=int, default=24)
    a = ap.parse_args()
    m = build(a.out, a.seed, a.n_train, a.n_test)
    print(f"[fixtures] wrote {len(m['sha256'])} files to {a.out} (seed={a.seed})")


if __name__ == "__main__":
    main()

"""Download a small, exact subset of COCO-2014 captions and Flickr30k for the FedCola loaders (WSL or AWS).

Only the *test* split is attacked (`validloader.dataset[target_id + i * target_id_increment]`), and the test index
order comes from FedCola's own split files. This script downloads those split files unchanged (pinned upstream
commit) and only the images that a contiguous range of test indices needs, so `target_id` points at the same image
as with the full dataset.

    python scripts/fetch_data_subset.py                          # both datasets, 128 distinct test images each
    python scripts/fetch_data_subset.py --root /home/ubuntu/mnt-disk/data --num-images 256 --workers 64
    export CENSOR_DATA_ROOT=$PWD/data/                           # then run scripts/run_attack.py (trailing slash!)

Layout under ROOT (= FedCola --data_path):
    coco/coco_{train,test}_ids.npy                 FedCola split files (caption/annotation ids)
    coco/annotations/captions_{train,val}2014.json (+ instances_{train,val}2014.json with --coco-instances)
    coco/all_images/COCO_val2014_*.jpg             only the selected test images
    {train,test}.csv                               FedCola Flickr30k split files ('|'-separated)
    flickr30k_images/*.jpg                         only the selected test images
    {coco,flickr30k}_subset.json                   manifest: index -> image + caption, distinct images, sources

Selection: starting at --start, every test index is kept until --num-images distinct images are covered, so any
target_id / increment inside the covered range works. The test splits list ~5 captions per image on consecutive
indices; the manifest's `stride_check` says which `target_id_increment` gives a distinct image per experiment.
`--coco-instances` (~95 MB more download) is needed only for the unimodal COCO datasets (Coco_img / Coco_txt).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEDCOLA_COMMIT = "ba90cf30f106077ac2ee9d1f04b1d1aee958be2e"     # imguangyu/FedCola main, 2025-02-04
FEDCOLA_RAW = f"https://raw.githubusercontent.com/imguangyu/FedCola/{FEDCOLA_COMMIT}/data"
COCO_ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
FLICKR_ZIP = "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip"


# ── HTTP helpers ─────────────────────────────────────────────────────────────────────────────────────────────
def session(workers: int) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=6, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"))
    s.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=workers))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=workers))
    s.headers["User-Agent"] = "censor-data-subset/1.0"
    return s


def get_range(s: requests.Session, url: str, start: int, end: int) -> bytes:
    """Bytes [start, end] inclusive; refuses a server that ignores Range (it would send the whole file)."""
    r = s.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    r.raise_for_status()
    if r.status_code != 206:
        raise RuntimeError(f"{url}: server ignored the Range header (HTTP {r.status_code})")
    return r.content


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def download(s: requests.Session, url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    r = s.get(url, timeout=300)
    r.raise_for_status()
    write_atomic(path, r.content)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file, enough for zipfile to read the central directory."""

    def __init__(self, s: requests.Session, url: str):
        r = s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError(f"{url}: no Range support")
        self.s, self.url = s, r.url                      # r.url = after redirects (e.g. the HF CDN)
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = get_range(self.s, self.url, self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data


class RemoteZip:
    """Extract single members of a remote zip with HTTP range requests (one request per member, thread-safe)."""

    def __init__(self, s: requests.Session, url: str):
        self.f = _HttpFile(s, url)
        with zipfile.ZipFile(self.f) as z:                # reads only the end record + central directory
            self.members = {i.filename: i for i in z.infolist()}

    def read(self, info: zipfile.ZipInfo) -> bytes:
        name_len = len(info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437"))
        want = 30 + name_len + 512 + info.compress_size  # 512: room for the local extra field
        blob = get_range(self.f.s, self.f.url, info.header_offset, min(info.header_offset + want, self.f.size) - 1)
        sig, *_rest, n, m = struct.unpack("<IHHHHHIIIHH", blob[:30])
        if sig != 0x04034B50:
            raise RuntimeError(f"bad local header for {info.filename}")
        start = 30 + n + m
        if start + info.compress_size > len(blob):      # unusually long extra field
            blob += get_range(self.f.s, self.f.url, info.header_offset + len(blob),
                              info.header_offset + start + info.compress_size - 1)
        data = blob[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            raw = data
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(data, -15)
        else:
            raise RuntimeError(f"{info.filename}: unsupported compression {info.compress_type}")
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            raise RuntimeError(f"{info.filename}: size/CRC mismatch")
        return raw

    def extract(self, name: str, path: Path) -> None:
        info = self.members[name]
        if path.exists() and path.stat().st_size == info.file_size:
            return
        write_atomic(path, self.read(info))


# ── subset selection ─────────────────────────────────────────────────────────────────────────────────────────
def select(images: list[str], start: int, num_images: int) -> list[int]:
    """Test indices from `start` on, until `num_images` distinct images are covered (all their caption rows)."""
    seen, idx = set(), []
    for i in range(start, len(images)):
        if images[i] not in seen:
            if len(seen) == num_images:
                break
            seen.add(images[i])
        idx.append(i)
    return idx


def stride_check(images: list[str], idx: list[int], strides=(1, 5, 10), num_exp=10) -> dict:
    """For each increment: how many of the first `num_exp` experiments from idx[0] hit distinct images."""
    out = {}
    for k in strides:
        picks = [idx[0] + j * k for j in range(num_exp) if idx[0] + j * k <= idx[-1]]
        out[str(k)] = {"experiments": len(picks), "distinct_images": len({images[p] for p in picks})}
    return out


def manifest(root: Path, name: str, idx: list[int], images: list[str], captions: list[str], sources: dict) -> dict:
    distinct = list(dict.fromkeys(images[i] for i in idx))
    m = {"dataset": name, "covered_test_indices": [idx[0], idx[-1]], "num_indices": len(idx),
         "num_distinct_images": len(distinct),
         "first_index_per_image": [next(i for i in idx if images[i] == im) for im in distinct],
         "stride_check": stride_check(images, idx), "sources": sources,
         "items": [{"index": i, "image": images[i], "caption": captions[i]} for i in idx]}
    (root / f"{name}_subset.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def parallel(fn, items, workers: int, label: str) -> None:
    errors = []
    with ThreadPoolExecutor(workers) as ex:
        for item, exc in zip(items, ex.map(lambda it: _try(fn, it), items)):
            if exc:
                errors.append(f"{item}: {exc}")
    if errors:
        raise RuntimeError(f"{label}: {len(errors)} failed, e.g. {errors[:3]}")
    print(f"  {label}: {len(items)} ok")


def _try(fn, item):
    try:
        fn(item)
        return None
    except Exception as exc:  # collected and raised by parallel()
        return exc


# ── datasets ─────────────────────────────────────────────────────────────────────────────────────────────────
def fetch_coco(s, root: Path, a) -> dict:
    coco = root / "coco"
    print("[coco] split files + annotations")
    for split in ("train", "test"):
        download(s, f"{FEDCOLA_RAW}/coco/coco_{split}_ids.npy", coco / f"coco_{split}_ids.npy")
    z = RemoteZip(s, COCO_ANN_ZIP)
    names = ["captions_train2014.json", "captions_val2014.json"]
    if a.coco_instances:
        names += ["instances_train2014.json", "instances_val2014.json"]
    parallel(lambda n: z.extract(f"annotations/{n}", coco / "annotations" / n), names, a.workers, "annotations")

    val = json.loads((coco / "annotations" / "captions_val2014.json").read_text(encoding="utf-8"))
    anns = {an["id"]: an for an in val["annotations"]}
    imgs = {im["id"]: im for im in val["images"]}
    test_ids = np.load(coco / "coco_test_ids.npy")
    missing = [int(t) for t in test_ids if int(t) not in anns]
    if missing:
        raise RuntimeError(f"{len(missing)} test ids are not val2014 caption ids, e.g. {missing[:5]}")
    images = [imgs[anns[int(t)]["image_id"]]["file_name"] for t in test_ids]
    captions = [anns[int(t)]["caption"].strip() for t in test_ids]
    idx = select(images, a.start, a.num_images)
    files = sorted({images[i] for i in idx})
    url = {im["file_name"]: im.get("coco_url") or f"http://images.cocodataset.org/val2014/{im['file_name']}"
           for im in val["images"]}
    print(f"[coco] {len(files)} images for test indices {idx[0]}..{idx[-1]}")
    parallel(lambda f: download(s, url[f], coco / "all_images" / f), files, a.workers, "images")
    return manifest(root, "coco", idx, images, captions, {
        "split_files": f"{FEDCOLA_RAW}/coco", "annotations": COCO_ANN_ZIP, "images": "images.cocodataset.org/val2014",
        "sha256": {p.name: sha256(p) for p in sorted(coco.glob("coco_*_ids.npy"))}})


def fetch_flickr(s, root: Path, a) -> dict:
    import pandas as pd
    print("[flickr30k] split files")
    for split in ("train", "test"):
        download(s, f"{FEDCOLA_RAW}/flickr30k/{split}.csv", root / f"{split}.csv")
    test = pd.read_csv(root / "test.csv", delimiter="|")       # same read as Flickr30kCap
    images = [str(x) for x in test["image_name"]]
    captions = [str(x).strip() for x in test[" comment"].values]
    idx = select(images, a.start, a.num_images)
    files = sorted({images[i] for i in idx})
    print(f"[flickr30k] {len(files)} images for test indices {idx[0]}..{idx[-1]} (reading the zip index)")
    z = RemoteZip(s, FLICKR_ZIP)
    by_base = {Path(n).name: n for n in z.members if n.lower().endswith(".jpg")}
    absent = [f for f in files if f not in by_base]
    if absent:
        raise RuntimeError(f"{len(absent)} images not in {FLICKR_ZIP}, e.g. {absent[:5]}")
    parallel(lambda f: z.extract(by_base[f], root / "flickr30k_images" / f), files, a.workers, "images")
    return manifest(root, "flickr30k", idx, images, captions, {
        "split_files": f"{FEDCOLA_RAW}/flickr30k", "images": FLICKR_ZIP,
        "sha256": {n: sha256(root / n) for n in ("train.csv", "test.csv")}})


# ── verification through the repo's own loader classes ─────────────────────────────────────────────────────
def verify(root: Path, m: dict) -> None:
    from PIL import Image
    sys.path.insert(0, str(PROJECT_ROOT))
    if m["dataset"] == "coco":
        from FedCola.src.datasets.coco import CocoCaptionsCap
        ds = CocoCaptionsCap(root=str(root / "coco" / "all_images"),
                             annFile=str(root / "coco" / "annotations" / "captions_val2014.json"),
                             ids=np.load(root / "coco" / "coco_test_ids.npy"), modality="img+txt")
    else:
        from FedCola.src.datasets.flickr30k import Flickr30kCap
        ds = Flickr30kCap(root=str(root), split="test", modality="img+txt")
    for it in m["items"]:
        img, cap = ds[it["index"]]                       # tokenizer=None -> the raw caption string
        if not isinstance(img, Image.Image) or img.size[0] < 32 or cap.strip() != it["caption"]:
            raise RuntimeError(f"{m['dataset']} index {it['index']}: loader output does not match the manifest")
    print(f"[verify] {m['dataset']}: {len(m['items'])} test indices load through "
          f"{type(ds).__name__} ({m['num_distinct_images']} distinct images); stride_check {m['stride_check']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("CENSOR_DATA_ROOT") or PROJECT_ROOT / "data"))
    ap.add_argument("--datasets", nargs="+", choices=("coco", "flickr30k"), default=["coco", "flickr30k"])
    ap.add_argument("--start", type=int, default=0, help="first test index to cover")
    ap.add_argument("--num-images", type=int, default=128, help="distinct test images to cover per dataset")
    ap.add_argument("--coco-instances", action="store_true", help="also fetch instances_*2014.json (Coco_img/Coco_txt)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    s = session(a.workers)
    for name in a.datasets:
        m = (fetch_coco if name == "coco" else fetch_flickr)(s, root, a)
        if not a.no_verify:
            verify(root, m)
    print(f"\nexport CENSOR_DATA_ROOT={root}/")


if __name__ == "__main__":
    main()

"""Gather every synced result.json into ONE flat table, results/registry.csv (prep_experiments B6): one row per finished
job, Excel-friendly. Reads results/runs/<machine>/<key>/export/result.json (written by run_one.py, synced by
sync_back.sh). A key finished on two machines keeps the first by machine name and is reported.

    python scripts/exp/collect.py
    python scripts/exp/collect.py --local cyberserver1     # ON that machine: its own runs -> results/registry_cyberserver1.csv
                                                           # (untracked, so the checkout stays clean for run_one.py)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

COLS = ["run_key", "xids", "machine", "gpu", "target_id", "caption_id", "seed", "code_version", "commit", "dirty", "env_lock",
        "status", "arch", "pretrained", "dataset", "attack", "optim", "clip_schedule", "defense", "img_indices",
        "txt_indices", "restarts", "patch_prior_form", "clip_conf_mode", "img_match_weight", "defence",
        "defence_strength", "defence_clip", "img_steps", "txt_steps",
        "lpips_vgg", "lpips_alex", "psnr", "ssim", "mse", "es_lpips_vgg", "es_lpips_alex", "es_psnr", "es_ssim",
        "text_bleu", "text_rouge1", "text_rougeL", "text_perfect_match", "text_length_iter", "text_perf_iter",
        "img_conv_step", "txt_conv_step", "txt_stop_step", "tg_sha256", "tg_norm", "wall_seconds",
        "attack_wall_seconds", "peak_mem_gb", "num_images", "victim_state", "victim_sha256", "final_png", "cell"]


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(common.REPO))
    except ValueError:
        return str(p)


def flatten(r: dict, path: Path) -> dict:
    c, m, e, t = r["config"], r["metrics"], r["metrics_es"], r["text"]
    st = (r.get("stops") or [{}])[0]
    row = {"run_key": r["run_key"], "xids": ";".join(r.get("xids", [])), "machine": r["machine"], "gpu": r["gpu"],
           "target_id": r["target_id"], "caption_id": r.get("caption_id", r["target_id"]), "seed": r["seed"], "code_version": r.get("code_version"),
           "commit": r["commit"][:10], "dirty": r["dirty"], "env_lock": r["env_lock"], "status": r["status"],
           "arch": c.get("arch"), "pretrained": c.get("pretrained"), "dataset": c.get("dataset"),
           "attack": c.get("attack"), "optim": c.get("optim"), "clip_schedule": c.get("clip_schedule"),
           "defense": c.get("defense"), "img_indices": c.get("img_indices"), "txt_indices": c.get("txt_indices"),
           "restarts": c.get("restarts"), "patch_prior_form": c.get("patch_prior_form"),
           "clip_conf_mode": c.get("clip_conf_mode"), "img_match_weight": c.get("img_match_weight"),
           "defence": c.get("defence", "none"), "defence_strength": c.get("defence_strength"),
           "defence_clip": c.get("defence_clip"),
           "img_steps": c.get("img_steps"), "txt_steps": c.get("txt_steps"),
           **{k: m.get(k) for k in ("lpips_vgg", "lpips_alex", "psnr", "ssim", "mse")},
           **{f"es_{k}": e.get(k) for k in ("lpips_vgg", "lpips_alex", "psnr", "ssim")},
           **{f"text_{k}": t.get(k) for k in ("bleu", "rouge1", "rougeL", "perfect_match", "length_iter", "perf_iter")},
           "img_conv_step": (st.get("img") or {}).get("conv_step"), "txt_conv_step": (st.get("txt") or {}).get("conv_step"),
           "txt_stop_step": (st.get("txt") or {}).get("stop_step"),
           "tg_sha256": r["true_gradient"].get("sha256"), "tg_norm": r["true_gradient"].get("norm"),
           "wall_seconds": r["wall_seconds"], "attack_wall_seconds": r.get("attack_wall_seconds"),
           "peak_mem_gb": r.get("peak_mem_gb"),
           "num_images": c.get("num_images", 1), "victim_state": c.get("victim_state", "untrained"),
           "victim_sha256": (r.get("victim") or {}).get("sha256"),
           "final_png": _rel(path.parent.parent / r["files"]["final"]) if r["files"].get("final") else "",
           "cell": json.dumps(r["cell"], sort_keys=True)}
    for k, v in r["cell"].items():
        row[f"cell.{k}"] = v
    return row


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", metavar="MACHINE", help="read this machine's own output_root/runs instead of results/runs")
    a = ap.parse_args()
    if a.local:
        src = sorted(common.runs_root(common.machine(a.local, need=("output_root",))).glob("*/export/result.json"))
        out = common.RESULTS / f"registry_{a.local}.csv"
    else:
        src = sorted((common.RESULTS / "runs").glob("*/*/export/result.json"))
        out = common.RESULTS / "registry.csv"
    rows, seen = [], {}
    for p in src:
        r = json.loads(p.read_text())
        if r["run_key"] in seen:
            print(f"[collect] {r['run_key']} also finished on {r['machine']} (kept {seen[r['run_key']]})")
            continue
        seen[r["run_key"]] = r["machine"]
        rows.append(flatten(r, p))
    cols = COLS + sorted({k for r in rows for k in r if k.startswith("cell.")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"[collect] {len(rows)} finished jobs -> {out}")


if __name__ == "__main__":
    main()

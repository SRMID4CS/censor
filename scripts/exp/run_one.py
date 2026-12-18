"""Run ONE job by run key, with claiming and a result record (prep_experiments B5, B6). Many jobs: run_local.py.

    python scripts/exp/run_one.py --machine laptop --key 0fbd7c39248de7e1

Per key, in $CENSOR_OUTPUT_ROOT/runs/<key>/:
  DONE / FAILED (json)  -> skipped unless --force;  RUNNING (claimed atomically, runner alive) -> skipped
  job.json              the manifest row, machine, commit, env lock hash
  run.log               scripts/run_attack.py output
  out/<run dir>/        the attack's own run folder (main.log, tables, PNGs, runtime_report.json, ...)
  export/               the small files synced back: result.json (< 10 kB), gt / final / es PNGs
Refuses a dirty working tree (tracked files) unless --allow-dirty: every result must name the code that made it.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def env_lock(prof: dict) -> str:
    """sha256[:16] of `pip freeze`; the freeze itself goes to <output_root>/env_lock/<hash>.txt (synced back)."""
    txt = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    h = hashlib.sha256(txt.encode()).hexdigest()[:16]
    d = Path(os.path.expanduser(str(prof["output_root"]))) / "env_lock"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / f"{h}.txt").exists():
        (d / f"{h}.txt").write_text(txt)
    return h


def _last_row(path: str) -> dict:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return rows[-1] if rows else {}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _rows(path: str) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8")))


def _text_mean(rows: list[dict], keys) -> dict:
    """F10 (batch > 1): the mean of each text field over the batch's rows (None if a field is not numeric)."""
    out = {}
    for k in keys:
        vals = [_f(r.get(k)) if str(r.get(k)) not in ("True", "False") else float(r.get(k) == "True") for r in rows]
        out[k] = None if any(v is None for v in vals) or not vals else sum(vals) / len(vals)
    return out


def build_result(run_dir: Path, job: dict, flat: dict, prof: dict, lock: str, git: dict, wall: float) -> dict:
    """result.json from the attack's own records (no change to the attack loop)."""
    rr_files = glob.glob(str(run_dir / "out" / "*" / "runtime_report.json"))
    if len(rr_files) != 1:
        raise RuntimeError(f"expected one attack run folder under {run_dir / 'out'}, found {len(rr_files)}")
    adir = Path(rr_files[0]).parent
    rr = json.loads(Path(rr_files[0]).read_text())
    ts = json.loads((adir / "target_selection.json").read_text())
    tg = (ts.get("true_gradients") or [{}])[0]
    sel = (ts.get("selections") or [{}])[0]
    dfc = (ts.get("defences") or [{}])[0]
    tid = job["target_id"]
    ep = adir / "epoch_0"
    met = _last_row(str(ep / "table_Metrics.csv"))
    layers = sorted({int(k.split("_")[2]) for k in met if k.startswith("Best_first_") and k.endswith("_psnr")})
    if layers:                                               # GAN path: the final layer's best-so-far row
        pre, es_pre, png = f"Best_first_{layers[-1]}_layer_", "es_converged_", ep / f"Best_first_{layers[-1]}_layer" / f"{tid}_gen.png"
    else:                                                    # GAN-free joint path
        pre, es_pre, png = "joint_", "joint_es_converged_", ep / "joint" / f"{tid}_gen.png"
    pick = lambda p: {"lpips_vgg": _f(met.get(p + "lpips(vgg)")), "lpips_alex": _f(met.get(p + "lpips(alex)")),
                      "psnr": _f(met.get(p + "psnr")), "ssim": _f(met.get(p + "ssim")), "mse": _f(met.get(p + "mse_i"))}
    txt_path = ep / "table_Metrics_Text.csv"
    txt = _last_row(str(txt_path)) if txt_path.exists() else {}
    n_img = int(flat.get("num_images") or 1)
    bm_path = ep / f"batch_match_{tid}.json"                 # F10: batch > 1 (src/pipeline/batch_match.py)
    bm = json.loads(bm_path.read_text()) if bm_path.exists() else None
    txt_keys = ("bleu", "rouge1", "rougeL", "perfect_match", "length_iter", "perf_iter", "inferred_length", "true_length")
    batch = None
    if n_img > 1:
        txt_rows = _rows(str(txt_path))[-n_img:] if txt_path.exists() else []
        txt = _text_mean(txt_rows, txt_keys)
        entry = (bm or {}).get("entries", {}).get(pre[:-1], {})
        per_text = {int(r["target_id"]): {k: r.get(k) for k in ("bleu", "rouge1", "perfect_match")} for r in txt_rows}
        per_image = [dict(pi, text=per_text.get(pi["target_id"])) for pi in entry.get("per_image", [])]
        batch = {"size": n_img, "target_ids": (bm or {}).get("target_ids"), "entry": pre[:-1],
                 "perm": entry.get("perm"), "per_image": per_image}
    es_path = ep / f"early_stop_{tid}.json"
    es = json.loads(es_path.read_text()) if es_path.exists() else {}
    ci_path = ep / f"class_init_{tid}.json"                  # BigGAN class (src/attack/class_init.py)
    ci = json.loads(ci_path.read_text()) if ci_path.exists() else None
    exp = run_dir / "export"
    exp.mkdir(exist_ok=True)
    files = {}
    for name, src in (("gt", ep / f"{tid}_gt.png"), ("final", png),
                      ("es", ep / ("joint_es_converged" if not layers else "es_converged") / f"{tid}_gen.png")):
        if src.exists():
            shutil.copyfile(src, exp / f"{name}.png"); files[name] = f"export/{name}.png"
    for t in ((batch or {}).get("target_ids") or [])[1:]:     # F10: every image of the batch (matched order)
        for name, src in (("gt", ep / f"{t}_gt.png"), ("final", png.parent / f"{t}_gen.png")):
            if src.exists():
                shutil.copyfile(src, exp / f"{name}_{t}.png"); files[f"{name}_{t}"] = f"export/{name}_{t}.png"
    tr = ep / f"trace_{tid}.jsonl"                            # the run loop writes into its epoch folder
    if tr.exists():                                          # F1: the per-step trace, gzipped (~0.2 MB for GIFD)
        import gzip
        with open(tr, "rb") as fi, gzip.open(exp / "trace.jsonl.gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        files["trace"] = "export/trace.jsonl.gz"
    return {
        "schema": 1, "run_key": job["run_key"], "xids": job.get("xids", [job["xid"]]), "cell": job["cell"],
        "target_id": tid, "caption_id": (sel.get("caption_ids") or [tid])[0], "seed": job["seed"], "code_version": job.get("code_version"),
        "commit": git["commit"], "dirty": git["dirty"], "machine": prof["name"], "host": socket.gethostname(),
        "gpu": rr.get("environment", {}).get("device_name"), "torch": rr.get("environment", {}).get("torch"),
        "env_lock": lock, "status": rr.get("status"),
        "config": {"arch": job.get("model_name"), "pretrained": job.get("pretrained"),
                   "dataset": flat.get("dataset"), "attack": job["cell"].get("attack"), "optim": flat.get("optim"),
                   "img_steps": (sum(flat["steps"]) if flat.get("img_recon_method") == "GAN_based" and flat.get("steps")
                                 else flat.get("img_max_iterations")),
                   "txt_steps": flat.get("txt_max_iterations"), "clip_schedule": flat.get("clip_schedule"),
                   "clip_conf_mode": flat.get("CLIP_confidence_schedule"),
                   "img_match_weight": flat.get("img_match_weight", 1.0),
                   "weights": {k: flat.get(k) for k in ("total_variation", "patch_prior", "CLIP_confidence_alpha",
                                                        "CLIP_confidence_temp", "clip_warmup_theta", "clip_warmup_rho")},
                   "defence": flat.get("defence", "none"), "defence_strength": flat.get("defence_strength"),
                   "defence_clip": flat.get("defence_clip") if flat.get("defence") == "dp_gauss" else None,
                   "unrelated_target_offset": flat.get("unrelated_target_offset"),
                   "clip_terms": {k: flat.get(k) for k in ("CLIP_loss", "CLIP_fused_loss", "CLIP_confidence_loss")},
                   "clip_lambda_txt": flat.get("CLIP_lambda_txt"), "clip_txt_gate": flat.get("clip_txt_gate", "none"),
                   "defense": flat.get("defense_method"),
                   "defense_setting": flat.get("defense_setting"), "img_indices": flat.get("img_indices"),
                   "txt_indices": flat.get("txt_indices"), "num_images": flat.get("num_images"),
                   "victim_state": flat.get("victim_state", "untrained"),
                   "restarts": flat.get("restarts"), "patch_prior": flat.get("patch_prior"),
                   "patch_prior_form": flat.get("patch_prior_form"), "set_seed": flat.get("set_seed"),
                   "speed": {k: flat.get(k) for k in ("fast_closure", "clip_cache", "cublas_workspace_pin",
                                                      "early_stop_gan_txt_plateau", "deterministic")},
                   "class_init": {k: flat.get(k) for k in ("init_ys", "ys_screen", "ys_screen_prob", "ys_lr",
                                                           "ys_tau_end")}},
        "class_init": ci,
        "victim": (rr.get("notes") or {}).get("victim"),          # F11: untrained, or the trained checkpoint + sha256
        "true_gradient": {"sha256": tg.get("sha256"), "norm": tg.get("norm")},
        "observed_gradient_norm": dfc.get("norm_after", tg.get("norm")),
        "metrics": pick(pre), "metrics_es": pick(es_pre),
        "text": {k: txt.get(k) for k in txt_keys},
        "batch": batch,
        "stops": [{side: {k: r.get(side, {}).get(k) for k in ("steps_run", "conv_step", "stop_step", "stop_reason")}
                   for side in ("img", "txt")} for r in es.get("restarts", [])],
        "wall_seconds": round(wall, 1), "attack_wall_seconds": rr.get("wall_seconds"),
        "peak_mem_gb": round((rr.get("cuda_max_memory_allocated_bytes") or 0) / 2**30, 3),
        "files": files, "attack_run_dir": str(adir.relative_to(run_dir)),
    }


def run_key_job(key: str, prof: dict, a: argparse.Namespace, git: dict, lock: str) -> str:
    job = common.find_job(key)
    run_dir = common.runs_root(prof) / key
    run_dir.mkdir(parents=True, exist_ok=True)
    st = common.state(run_dir, float(prof["max_wall_hours"]))
    if st in ("done", "running") and not a.force:
        print(f"[run_one] {key} {st}: skipped"); return st
    if st == "failed" and not (a.force or a.retry_failed):
        print(f"[run_one] {key} failed before: skipped (--retry-failed)"); return st
    if not common.claim(run_dir, float(prof["max_wall_hours"]), machine=prof["name"], pid=os.getpid(),
                        slurm_job=os.environ.get("SLURM_JOB_ID"), gpu=os.environ.get("CUDA_VISIBLE_DEVICES")):
        print(f"[run_one] {key} taken by another worker: skipped"); return "running"
    for m in ("DONE", "FAILED"):
        if (run_dir / m).exists():
            (run_dir / m).unlink()
    if (run_dir / "out").exists():                      # a previous partial attempt of THIS key (small, own folder)
        shutil.move(str(run_dir / "out"), str(run_dir / f"out.prev.{int(time.time())}"))
    flat, argv, variant = common.resolve(job["overrides"])
    if common.run_key(flat, argv, variant) != key:
        raise RuntimeError(f"{key}: the resolved config no longer gives this key (code or presets changed since "
                           f"plan.py; re-plan, or bump CODE_VERSION if the numbers change)")
    job["model_name"] = argv[argv.index("--model_name") + 1] if "--model_name" in argv else None
    job["pretrained"] = "--pretrained" in argv
    (run_dir / "job.json").write_text(json.dumps({**job, "machine": prof["name"], "git": git, "env_lock": lock},
                                                 indent=1, default=str))
    env = common.machine_env(prof)
    env["CENSOR_OUTPUT_ROOT"] = str(run_dir / "out")
    cmd = [sys.executable, "scripts/run_attack.py", f"paths={prof['paths_preset']}", *job["overrides"]]
    t0 = time.time()
    with open(run_dir / "run.log", "w") as log:
        log.write(" ".join(cmd) + "\n"); log.flush()
        rc = subprocess.run(cmd, cwd=common.REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    try:
        if rc != 0:
            raise RuntimeError(f"run_attack.py exit {rc} (see {run_dir / 'run.log'})")
        res = build_result(run_dir, job, flat, prof, lock, git, wall)
        (run_dir / "export" / "result.json").write_text(json.dumps(res, indent=1, default=str))
        common.write_marker(run_dir, "DONE", wall_seconds=round(wall, 1))
        out = "done"
    except Exception as e:  # noqa: BLE001 — record and continue with the next key
        common.write_marker(run_dir, "FAILED", error=f"{type(e).__name__}: {e}", wall_seconds=round(wall, 1))
        out = "failed"
    (run_dir / "RUNNING").unlink(missing_ok=True)
    print(f"[run_one] {key} {out} in {wall:.0f}s ({job['xid']} {job['cell']} target {job['target_id']})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--key", action="append", required=True)
    ap.add_argument("--allow-dirty", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    prof = common.machine(a.machine, need=("output_root", "data_root", "assets", "paths_preset"))
    git = common.git_state()
    if git["dirty"] and not a.allow_dirty:
        sys.exit(f"[run_one] refusing: tracked files modified ({git['dirty_files']}); commit, or pass --allow-dirty")
    lock = env_lock(prof)
    for k in a.key:
        run_key_job(k, prof, a, git, lock)


if __name__ == "__main__":
    main()

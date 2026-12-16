"""Shared pieces of the experiment tooling (prep_experiments Phase B): definitions -> jobs, run keys, manifests, machine
profiles, run-folder markers. Stdlib + PyYAML; the Hydra compose is imported lazily (it is only needed by plan.py and
run_one.py).

Layout
  experiments/defs/<XID>.yaml          one experiment: axes, fixed overrides, targets, seeds, reference, paper table
  experiments/manifests/<XID>.csv      one row per job = (cell, target, seed); written by plan.py
  experiments/queues/<name>.queue      ordered work list of a machine: one `XID [axis=level,level ...]` per line
  $CENSOR_OUTPUT_ROOT/runs/<key>/      one folder per run key (shared by every experiment that needs that job):
      job.json  RUNNING | DONE | FAILED  run.log  out/<attack run dir>/  export/{result.json, *.png}
  results/runs/<machine>/<key>/        the synced small files (sync_back.sh)
  results/registry.csv                 one row per finished job (collect.py)
"""
from __future__ import annotations

import csv
import functools
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFS = REPO / "experiments" / "defs"
MANIFESTS = REPO / "experiments" / "manifests"
QUEUES = REPO / "experiments" / "queues"
RESULTS = REPO / "results"
MACHINES = REPO / "configs" / "machines.yaml"
MANIFEST_FIELDS = ["run_key", "xid", "cell", "target_id", "seed", "overrides", "priority", "paper", "code_version"]
# Flat keys that name WHERE a run reads / writes, not WHAT it computes: left out of the run key.
KEY_EXCLUDED_FLAT = {"output_dir", "model_load_dir", "data_path", "exp_name", "Introduction"}
KEY_EXCLUDED_ARGV = {"--data_path"}

sys.path.insert(0, str(REPO))


# ---- experiment definitions -> jobs --------------------------------------------------------------------------------
def load_def(xid: str) -> dict[str, Any]:
    d = yaml.safe_load((DEFS / f"{xid}.yaml").read_text(encoding="utf-8"))
    if d.get("id") != xid:
        raise ValueError(f"{DEFS / (xid + '.yaml')}: id {d.get('id')!r} != {xid!r}")
    return d


PROXY_TARGETS = REPO / "configs" / "proxy_targets.yaml"
TARGET_SETS = {"proxy": PROXY_TARGETS, "eval": REPO / "configs" / "eval_targets.yaml"}
BUDGETS = REPO / "configs" / "budget"
MSGI_DIR = REPO / "configs" / "msgi"


def target_ids(spec: dict[str, Any] | str) -> list[int]:
    """The id rule (D4): first, first + increment, ... (n ids); or an explicit list `ids`; or a named set:
    `proxy` (configs/proxy_targets.yaml: MSGI probes / defence calibration) or `eval` (configs/eval_targets.yaml:
    N_EVAL evaluation ids), optionally as {use: <set>, n: <fewer>} to take the first n of the set."""
    if isinstance(spec, str):
        spec = {"use": spec}
    if "use" in spec:
        base = yaml.safe_load(TARGET_SETS[spec["use"]].read_text(encoding="utf-8"))
        if "n" in spec and int(spec["n"]) > int(base["n"]):
            raise ValueError(f"targets: n={spec['n']} > the {spec['use']} set's {base['n']}")
        spec = {**base, **{k: v for k, v in spec.items() if k != "use"}}
    if "ids" in spec:
        return [int(i) for i in spec["ids"]]
    return [int(spec["first"]) + k * int(spec["increment"]) for k in range(int(spec["n"]))]


def _last(overrides: list[str], key: str) -> str | None:
    vals = [o.split("=", 1)[1] for o in overrides if o.split("=", 1)[0] == key]
    return vals[-1] if vals else None


def budget_overrides(name: str, overrides: list[str]) -> list[str]:
    """`budget: <name>` -> configs/budget/<name>.yaml[<attack preset>], minus keys the cell already sets (a level may
    override the budget, e.g. X08's reduced budget). `calibrated` exists only after X01."""
    path = BUDGETS / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"budget {name!r}: {path} does not exist" + (
            " yet; it is written after X01 (EXPERIMENTS.md, X01 'Decision after')" if name == "calibrated" else ""))
    table = yaml.safe_load(path.read_text(encoding="utf-8"))
    attack = _last(overrides, "attack")
    if attack not in table:
        raise KeyError(f"budget {name!r} has no entry for attack={attack!r} ({path})")
    have = {o.split("=", 1)[0].lstrip("+") for o in overrides}
    return [o for o in (table[attack] or []) if o.split("=", 1)[0].lstrip("+") not in have]


def msgi_overrides(mode: str | None, overrides: list[str]) -> list[str]:
    """`msgi: selected` -> +msgi=selected_<model> (configs/msgi/selected_<model>.yaml, written by msgi.py select
    after X05 / X06); `msgi: paper` or absent -> the presets' paper subsets."""
    if mode in (None, "paper"):
        return []
    if mode != "selected":
        raise ValueError(f"msgi: {mode!r} must be 'paper' or 'selected'")
    keys = {o.split("=", 1)[0] for o in overrides}
    if {"attack.flat.img_indices", "attack.flat.txt_indices"} <= keys:
        return []                                         # the cell sets both subsets itself (e.g. X10 -MSGI)
    model = _last(overrides, "model") or "fedcola_d6"
    if not (MSGI_DIR / f"selected_{model}.yaml").is_file():
        raise FileNotFoundError(f"msgi: selected needs {MSGI_DIR / ('selected_' + model + '.yaml')}: run X05 / X06, "
                                f"then scripts/exp/msgi.py select --model {model}")
    return [f"+msgi=selected_{model}"]


def expand(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of the axes x targets x seeds. Each axis maps level -> list of Hydra overrides.
    `exclude`: list of partial cells ({axis: level}) to drop. `budget: <name>` appends the per-attack budget of
    configs/budget/<name>.yaml; `msgi: selected` appends the X05 / X06 subset choice per victim.
    Batch > 1 (F10, X14): a cell with `attack.flat.num_images=B` attacks B consecutive target ids per job; the ids are
    cut into whole batches (an incomplete tail is dropped) and the job's target_id is the batch's first id (the run
    loop reads target_id, target_id + increment, ...; plan.py checks that increment equals the id step)."""
    axes = d.get("axes", {})
    names = list(axes)
    excl = d.get("exclude", []) or []
    jobs = []
    for levels in itertools.product(*[list(axes[a]) for a in names]):
        cell = dict(zip(names, levels))
        if any(all(cell.get(k) == v for k, v in e.items()) for e in excl):
            continue
        ov = list(d.get("fixed", []) or [])
        for a, lv in cell.items():
            ov += list(axes[a][lv] or [])
        if d.get("budget"):
            ov += budget_overrides(d["budget"], ov)
        ov += msgi_overrides(d.get("msgi"), ov)
        tids = target_ids(d["targets"])
        batch = int(_last(ov, "attack.flat.num_images") or 1)
        if batch > 1:   # F10: one job per whole batch of consecutive ids
            tids = [tids[k] for k in range(0, len(tids) - batch + 1, batch)]
        for tid in tids:
            for seed in d.get("seeds", [0]):
                jobs.append({"xid": d["id"], "cell": cell, "target_id": tid, "seed": int(seed),
                             "overrides": ov + [f"targets.flat.target_id={tid}", "targets.flat.num_exp=1",
                                                f"attack.flat.set_seed={int(seed)}"],
                             "priority": d.get("priority", ""), "paper": d.get("paper", "")})
    return jobs


# ---- run keys --------------------------------------------------------------------------------------------------------
def resolve(overrides: list[str]) -> tuple[dict[str, Any], list[str], str]:
    """(flat config, FedCola argv, variant) exactly as scripts/run_attack.py builds them (in-process Hydra compose)."""
    from src.config import compose_attack, to_legacy, validate_legacy_cfg, variant_of
    cfg = compose_attack(overrides=list(overrides))
    flat, argv = to_legacy(cfg)
    validate_legacy_cfg(flat)
    return flat, list(argv), variant_of(cfg)


def _canon_argv(argv: list[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in KEY_EXCLUDED_ARGV:
            skip = True
            continue
        out.append(a)
    return out


def run_key(flat: dict[str, Any], argv: list[str], variant: str) -> str:
    """sha256 (first 16 hex) of the resolved config minus path keys + the FedCola argv minus paths + CODE_VERSION.
    The target id and the seeds are inside the flat config, so equal jobs from different experiments share a key."""
    from src.version import CODE_VERSION
    payload = {"flat": {k: v for k, v in flat.items() if k not in KEY_EXCLUDED_FLAT},
               "argv": _canon_argv(argv), "variant": variant, "code_version": CODE_VERSION}
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---- manifests -------------------------------------------------------------------------------------------------------
def read_manifest(xid: str) -> list[dict[str, Any]]:
    p = MANIFESTS / f"{xid}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run  python scripts/exp/plan.py --exp {xid}")
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows:
        r["cell"] = json.loads(r["cell"]); r["overrides"] = json.loads(r["overrides"])
        r["target_id"] = int(r["target_id"]); r["seed"] = int(r["seed"])
    return rows


def write_manifest(xid: str, rows: list[dict[str, Any]]) -> Path:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    p = MANIFESTS / f"{xid}.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k, "") for k in MANIFEST_FIELDS},
                        "cell": json.dumps(r["cell"], sort_keys=True), "overrides": json.dumps(r["overrides"])})
    return p


def all_manifest_rows() -> list[dict[str, Any]]:
    rows = []
    for p in sorted(MANIFESTS.glob("*.csv")):
        rows += read_manifest(p.stem)
    return rows


def find_job(key: str) -> dict[str, Any]:
    rows = [r for r in all_manifest_rows() if r["run_key"] == key]
    if not rows:
        raise KeyError(f"run key {key} is in no manifest under {MANIFESTS}")
    job = dict(rows[0])
    job["xids"] = sorted({r["xid"] for r in rows})
    return job


def select(rows: list[dict[str, Any]], filters: list[str] | None, shard: str | None) -> list[dict[str, Any]]:
    """--filter axis=level[,level...] / target_id=10 / seed=0 (every filter must match, a comma means "any of");
    --shard i/N (by position, after filtering)."""
    out = []
    for r in rows:
        ok = True
        for f in filters or []:
            k, v = f.split("=", 1)
            have = r["cell"].get(k) if k in r["cell"] else r.get(k)
            if str(have) not in v.split(","):
                ok = False
        if ok:
            out.append(r)
    seen, uniq = set(), []
    for r in out:                                            # one job per key (a key may appear twice in a def)
        if r["run_key"] not in seen:
            seen.add(r["run_key"]); uniq.append(r)
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        uniq = [r for j, r in enumerate(uniq) if j % n == i]
    return uniq


def read_queue(name: str) -> list[tuple[str, list[str]]]:
    """experiments/queues/<name>.queue: one line per step, `XID [axis=level[,level...] ...]`, run in file order."""
    p = QUEUES / f"{name}.queue"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; have {sorted(q.stem for q in QUEUES.glob('*.queue'))}")
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        words = line.split("#", 1)[0].split()
        if words:
            bad = [w for w in words[1:] if "=" not in w]
            if bad:
                raise ValueError(f"{p}: {line!r}: expected axis=level, got {bad}")
            out.append((words[0], words[1:]))
    return out


def select_jobs(exps: list[str] | None, queue: str | None, filters: list[str] | None = None,
                shard: str | None = None) -> list[dict[str, Any]]:
    """The jobs of --exp X [Y ...] or of --queue NAME, in order, one row per run key. A step that selects nothing is an
    error (a typo in an axis or level would otherwise skip work silently)."""
    steps = read_queue(queue) if queue else [(x, []) for x in exps or []]
    rows = []
    for xid, fl in steps:
        got = select(read_manifest(xid), fl + list(filters or []), None)
        if not got and not (queue and filters):
            raise ValueError(f"{xid} {' '.join(fl + list(filters or []))}: selects no job of its manifest")
        rows += got
    return select(rows, None, shard)


# ---- machine profiles ------------------------------------------------------------------------------------------------
def machine(name: str, need: tuple[str, ...] = ()) -> dict[str, Any]:
    m = yaml.safe_load(MACHINES.read_text(encoding="utf-8"))
    if name not in m["machines"]:
        raise KeyError(f"machine {name!r} not in {MACHINES}: {sorted(m['machines'])}")
    prof = {**m.get("defaults", {}), **m["machines"][name], "name": name}
    missing = [k for k in need if prof.get(k) in (None, "OWNER")]
    if missing:
        raise ValueError(f"machine {name}: fill these fields in {MACHINES} first: {missing}")
    return prof


def machine_env(prof: dict[str, Any]) -> dict[str, str]:
    """The environment a run gets on this machine (= scripts/setup/env.sh with the profile's roots)."""
    env = dict(os.environ)
    a = os.path.expanduser(str(prof["assets"]))
    env.update(CENSOR_DATA_ROOT=os.path.expanduser(str(prof["data_root"])),
               CENSOR_OUTPUT_ROOT=os.path.expanduser(str(prof["output_root"])), CENSOR_ASSETS=a,
               HF_HOME=f"{a}/hf", TORCH_HOME=f"{a}/torch", CENSOR_BIGGAN_DIR=f"{a}/biggan",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_EVALUATE_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", CENSOR_MACHINE=prof["name"])
    return env


def runs_root(prof: dict[str, Any]) -> Path:
    return Path(os.path.expanduser(str(prof["output_root"]))) / "runs"


# ---- run-folder markers ----------------------------------------------------------------------------------------------
def state(run_dir: Path, wall_hours: float) -> str:
    """done | failed | running | stale | pending. Stale (re-runnable) = a RUNNING marker whose runner is gone: older
    than the machine's wall limit, its process died on this host, or its Slurm job left the queue."""
    if (run_dir / "DONE").exists():
        return "done"
    if (run_dir / "FAILED").exists():
        return "failed"
    r = run_dir / "RUNNING"
    if r.exists():
        try:
            m = json.loads(r.read_text()); started = m["started_epoch"]
        except FileNotFoundError:                            # finished between the two calls
            return state(run_dir, wall_hours)
        except Exception:  # noqa: BLE001 — a half-written marker counts as just started
            m, started = {}, r.stat().st_mtime
        return "stale" if time.time() - started >= wall_hours * 3600 or _runner_gone(m) else "running"
    return "pending"


def _runner_gone(m: dict[str, Any]) -> bool:
    """True only when it is certain that the process which wrote this RUNNING marker no longer exists."""
    if m.get("pid") and m.get("host") == socket.gethostname() and Path("/proc/self/cmdline").exists():
        try:
            cmd = Path(f"/proc/{m['pid']}/cmdline").read_bytes()
        except OSError:
            return True
        return m.get("proc", "run_one").encode() not in cmd  # the pid was reused (e.g. after a reboot)
    return bool(m.get("slurm_job")) and _slurm_job_gone(str(m["slurm_job"]))


@functools.lru_cache(maxsize=None)
def _slurm_job_gone(job: str) -> bool:
    """False when Slurm cannot be asked (no squeue here, controller timeout): never steal a job on a guess."""
    try:
        q = subprocess.run(["squeue", "-h", "-j", job, "-o", "%A"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return (q.returncode == 0 and not q.stdout.strip()) or "Invalid job id" in q.stderr


def done_wall(run_dir: Path) -> float:
    """Wall seconds of a finished job, 0 when it is not done (or its marker has no time)."""
    try:
        return float(json.loads((run_dir / "DONE").read_text()).get("wall_seconds") or 0)
    except (OSError, ValueError):
        return 0.0


def claim(run_dir: Path, wall_hours: float, **info: Any) -> bool:
    """Create RUNNING atomically (two workers on one shared disk cannot both get a key). False = somebody else has it."""
    r = run_dir / "RUNNING"
    if r.exists():
        if state(run_dir, wall_hours) == "running":
            return False
        try:
            r.replace(run_dir / "RUNNING.stale")
        except FileNotFoundError:                            # another worker removed it first
            pass
    tmp = run_dir / f".RUNNING.{socket.gethostname()}.{os.getpid()}"
    tmp.write_text(json.dumps(_marker(**info), indent=1, default=str))
    try:
        os.link(tmp, r)                                      # atomic, also on NFS; fails when RUNNING exists
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def _marker(**info: Any) -> dict[str, Any]:
    return {**info, "host": socket.gethostname(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "started_epoch": time.time()}


def write_marker(run_dir: Path, name: str, **info: Any) -> None:
    tmp = run_dir / f".{name}.tmp"
    tmp.write_text(json.dumps(_marker(**info), indent=1, default=str))
    tmp.replace(run_dir / name)


def git_state() -> dict[str, Any]:
    """Commit + dirty flag of the checkout. The -c flags match the Windows-side git config of the laptop checkout
    (core.autocrlf=true, core.filemode=false): WSL's git on that NTFS checkout otherwise reports every CRLF file and
    every file mode as modified. On a Linux-only clone (the cluster) they change nothing. results/ does not count: it
    holds outputs, and sync_back.sh rewrites results/registry.csv while a worker may be running on the laptop."""
    def g(*a):
        return subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", *a], cwd=REPO,
                              capture_output=True, text=True).stdout.strip()
    dirty = g("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results")
    return {"commit": g("rev-parse", "HEAD"), "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:20]}

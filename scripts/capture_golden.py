"""Capture the golden baseline: run each golden-set entry UNCHANGED and record what it computes.

Phase 0c of docs/REPO_PRACTICES_TRANSFER.md. The repo source is never modified: each run executes the
original entry script (``run_joint_mm_rec.py`` / ``run_mm_rec.py``) via ``runpy`` inside a fresh,
deterministic CPU subprocess, and *observes* it through monkey-patched wrappers that only read values.

Recorded per run, into ``<out>/<run>/``:

  spec.json        resolved argv, config, env, git hash, torch version, thread count, wall time, exit status
  config.yml       the exact YAML the entry read (base config + golden overrides, output_dir redirected)
  records.json     ordered event stream:
                     model     state_dict sha256 per tensor (named_parameters order = gradient currency),
                               model seed, RNG state digests right after model construction
                     g_true    per-tensor sha256 / shape / norm of the observed gradient, RNG digest
                     init      sha256 of every dummy-input / latent / class-vector initialisation
                     loss      every gradient-closure value (float.hex, exact) with its indices tag and the
                               regulariser components, in call order
                     score     every _score_trial value
                     result    per result row: name, reconstruction sha256, stats['opt'], label sha256,
                               RNG digest after the attack
                     config_m  the reconstructor's effective config at the end of reconstruct()
                     exception type, message and innermost repo frames, if the entry raised
  recon_<k>.pt     the k-th reconstruct() call's result tensors (to report max|Δ| on a mismatch)
  out/             the entry's own outputs (CSVs, PNGs, TXTs, main.log)
  child.log        stdout+stderr of the run

Why a subprocess per run: the code keeps process-global state (``DataHolder`` singleton, the import-time
``torch.manual_seed(123)`` in ``defense.py``, root-logger handlers), and ``PYTHONHASHSEED`` must be fixed
before the interpreter starts (Flickr's unimodal label map iterates a ``set`` of strings, survey B30).

    python scripts/capture_golden.py --out golden
    python scripts/capture_golden.py --out captures/phase1/<name> --runs G1_joint_biggan_cifar_cwsf,G3_joint_ganfree_cifar_mmgia
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import runpy
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET = PROJECT_ROOT / "tests" / "golden" / "golden_set.yaml"
NUM_THREADS = 8

# Set before the child interpreter starts. CPU only: GPU runs are not bit-reproducible across sessions.
DETERMINISM_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "OMP_NUM_THREADS": str(NUM_THREADS),
    "MKL_NUM_THREADS": str(NUM_THREADS),
    "PYTHONHASHSEED": "0",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_EVALUATE_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


# ── Spec resolution (parent side) ──────────────────────────────────────────────────────────────────
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def resolve_run_attack(run: dict, run_dir: Path) -> dict:
    """Hydra path: the child runs scripts/run_attack.py with the run's preset. The parent writes config.yml
    from the same composition (compose + to_legacy) so the verifier compares what the child will read."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.config import compose_attack, to_legacy
    token = run["name"].split("_")[0]
    overrides = [f"experiment=golden_{token}", f"+override.output_dir={run_dir / 'out'}"]
    flat, _ = to_legacy(compose_attack(overrides=overrides))
    (run_dir / "config.yml").write_text(yaml.dump(flat), encoding="utf-8")
    return {"name": run["name"], "covers": run.get("covers", ""), "entry": "scripts/run_attack.py",
            "via": "run_attack", "config_path": str(run_dir / "config.yml"),
            "argv": ["scripts/run_attack.py", *overrides]}


def resolve_run(gset: dict, run: dict, run_dir: Path) -> dict:
    """Merge defaults + run fields, write config.yml, and build argv exactly like the run-*.sh wrappers."""
    fields = {**gset["defaults"], **{k: v for k, v in run.items() if k not in ("overrides", "add_keys", "cli_set")}}
    with open(PROJECT_ROOT / run["config"], "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)          # same loader as the entry scripts
    for key, value in (run.get("overrides") or {}).items():
        if key not in config:
            raise KeyError(f"golden override {key!r} is not a key of {run['config']} — typo? "
                           "(keys the committed config lacks go under add_keys)")
        config[key] = value
    for key, value in (run.get("add_keys") or {}).items():    # stale committed configs (ledger B31)
        if key in config:
            raise KeyError(f"golden add_keys {key!r} already exists in {run['config']} — use overrides")
        config[key] = value
    config["output_dir"] = str(run_dir / "out")
    cfg_path = run_dir / "config.yml"
    cfg_path.write_text(yaml.dump(config), encoding="utf-8")
    with open(cfg_path, "r") as f:                              # load→dump→load must be the identity
        if yaml.load(f, Loader=yaml.FullLoader) != config:
            raise RuntimeError(f"YAML round trip changed {run['config']} — golden config would differ")

    cli: list[str] = []
    for tok in gset["cli_preset"]:
        if tok in ("{modalities}", "{Ks}"):
            cli += [str(v) for v in fields[tok[1:-1]]]
        else:
            cli.append(tok.format(**{k: v for k, v in fields.items() if isinstance(v, (str, int, float))}))
    if fields.get("pretrained"):
        cli.append("--pretrained")
    for flag, value in (run.get("cli_set") or {}).items():    # replace the value following an existing flag
        if flag not in cli:
            raise KeyError(f"cli_set flag {flag} is not in the CLI preset")
        cli[cli.index(flag) + 1] = str(value)
    return {
        "name": run["name"], "covers": run.get("covers", ""), "entry": run["entry"],
        "base_config": run["config"], "overrides": run.get("overrides") or {},
        "add_keys": run.get("add_keys") or {}, "cli_set": run.get("cli_set") or {},
        "config_path": str(cfg_path), "argv": [run["entry"], "--config", str(cfg_path), *cli],
    }


# ── Digests (child side; read-only, consume no RNG) ────────────────────────────────────────────────
def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest(t: Any) -> Any:
    import torch
    if t is None:
        return None
    if torch.is_tensor(t):
        c = t.detach().cpu().contiguous()
        return {"shape": list(c.shape), "dtype": str(c.dtype), "sha256": _sha(c.numpy().tobytes()),
                "norm": float(c.double().norm()) if c.is_floating_point() else None}
    if isinstance(t, (list, tuple)):
        return [digest(x) for x in t]
    return repr(t)


def rng_digest() -> dict:
    import numpy as np
    import torch
    st = np.random.get_state()
    return {"torch": _sha(torch.get_rng_state().numpy().tobytes()),
            "numpy": _sha(st[1].tobytes() + str(st[2]).encode()),
            "python": _sha(repr(random.getstate()).encode())}


def _hex(v: Any) -> Any:
    try:
        return float(v.item() if hasattr(v, "item") else v).hex()
    except (TypeError, ValueError):
        return repr(v)


def _jsonable(d: Any) -> Any:
    if isinstance(d, dict):
        return {str(k): _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, (str, int, float, bool)) or d is None:
        return d
    return digest(d) if hasattr(d, "detach") else repr(d)


class Recorder:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.events: list[dict] = []
        self.n_reconstruct = 0

    def add(self, kind: str, **payload: Any) -> None:
        self.events.append({"kind": kind, **payload})

    def dump(self) -> None:
        (self.run_dir / "records.json").write_text(json.dumps(self.events, indent=0), encoding="utf-8")


def install_hooks(rec: Recorder) -> None:
    """Wrap (never replace) the functions whose inputs/outputs the refactor must preserve."""
    import torch
    import inversefed
    import inversefed.reconstruction_algorithms as ra

    GR, MJ = ra.GradientReconstructor, ra.MultimodalJointGradientReconstructor

    orig_construct = inversefed.construct_model

    def construct_model(*a, **k):
        model, seed = orig_construct(*a, **k)
        rec.add("model", seed=seed, rng=rng_digest(),
                params=[[n, digest(p)["sha256"], list(p.shape)] for n, p in model.named_parameters()],
                buffers=[[n, digest(b)["sha256"]] for n, b in model.named_buffers()])
        return model, seed

    inversefed.construct_model = construct_model

    def wrap_reconstruct(orig):
        def reconstruct(self, input_data, labels, *a, **k):
            grads = list(input_data) if torch.is_tensor(input_data[0]) else [g for gl in input_data for g in gl]
            rec.add("g_true", cls=type(self).__name__, rng=rng_digest(), tensors=[digest(g) for g in grads],
                    labels=digest(labels), img_shape=list(k.get("img_shape", ())),
                    txt_shape=list(k.get("txt_shape", ())))
            out = orig(self, input_data, labels, *a, **k)
            idx = rec.n_reconstruct
            rec.n_reconstruct += 1
            rows, tensors = [], {}
            for j, row in enumerate(out or []):
                name, x, stats, lab = row[0], row[1], row[2], row[3]
                rows.append({"name": name, "x": digest(x), "opt": _hex(stats.get("opt")) if isinstance(stats, dict) else repr(stats),
                             "label": digest(lab)})
                if torch.is_tensor(x):
                    tensors[f"{j}:{name}:x"] = x.detach().cpu().clone()
                if torch.is_tensor(lab):
                    tensors[f"{j}:{name}:label"] = lab.detach().cpu().clone()
            torch.save(tensors, rec.run_dir / f"recon_{idx}.pt")
            rec.add("result", call=idx, rows=rows, rng=rng_digest())
            rec.add("config_m", call=idx, config=_jsonable(copy.copy(self.config)))
            return out
        return reconstruct

    GR.reconstruct = wrap_reconstruct(GR.reconstruct)        # GradientReconstructor instances
    MJ.reconstruct = wrap_reconstruct(MJ.reconstruct)        # joint instances (MJ overrides, never calls super)

    for meth in ("_init_images", "_init_text_embeds", "init_dummy_z"):
        def make(orig, m=meth):
            def wrapped(self, *a, **k):
                out = orig(self, *a, **k)
                rec.add("init", fn=m, value=digest(out))
                return out
            return wrapped
        setattr(GR, meth, make(getattr(GR, meth)))

    orig_init_var = GR.init_var

    def init_var(self, *a, **k):
        out = orig_init_var(self, *a, **k)
        rec.add("init", fn="init_var.ys", value=digest(list(self.ys)))
        return out

    GR.init_var = init_var

    orig_closure = GR._gradient_closure

    def _gradient_closure(self, *a, **k):
        closure = orig_closure(self, *a, **k)
        losses = a[4] if len(a) > 4 else k.get("losses")
        tag = str(k.get("indices", a[5] if len(a) > 5 else "def"))

        def wrapped():
            v = closure()
            rec.add("loss", tag=tag, v=_hex(v), parts=[_hex(x) for x in (losses or [])])
            return v
        return wrapped

    GR._gradient_closure = _gradient_closure

    orig_score = GR._score_trial

    def _score_trial(self, *a, **k):
        v = orig_score(self, *a, **k)
        rec.add("score", tag=str(k.get("indices", "def")), v=_hex(v))
        return v

    GR._score_trial = _score_trial


def child(run_dir: Path) -> int:
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(NUM_THREADS)
    # GAN-free configs leave `set_seed:` empty, so construct_model draws the victim seed from the UNSEEDED
    # global numpy RNG (ledger B32): every run would attack a different victim. Seeding the global numpy /
    # python RNG here pins that draw while still executing the real `set_seed: None` path. Seeded runs are
    # unaffected: construct_model reseeds numpy/python/torch before any draw that matters.
    import numpy as np
    np.random.seed(0)
    random.seed(0)
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    rec = Recorder(run_dir)
    install_hooks(rec)
    sys.argv = list(spec["argv"])
    code = 0
    try:
        runpy.run_path(str(PROJECT_ROOT / spec["entry"]), run_name="__main__")
    except BaseException as exc:                                # record, never mask: exit code stays non-zero
        frames = [f"{Path(fr.filename).resolve().relative_to(PROJECT_ROOT) if str(fr.filename).startswith(str(PROJECT_ROOT)) else fr.filename}:{fr.lineno}"
                  for fr in traceback.extract_tb(exc.__traceback__)]
        rec.add("exception", type=type(exc).__name__, message=str(exc)[:500],
                repo_frames=[f for f in frames if not f.startswith("/") and "site-packages" not in f][-6:])
        traceback.print_exc()
        code = 3
    finally:
        rec.dump()
    return code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "golden")
    ap.add_argument("--runs", default="", help="comma-separated run names (default: all)")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per run")
    ap.add_argument("--via", choices=("legacy", "run_attack"), default="legacy",
                    help="legacy: run the entry script named in golden_set.yaml (shell-wrapper path); "
                         "run_attack: compose configs/experiment/golden_G<n>.yaml and run scripts/run_attack.py")
    ap.add_argument("--_child", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._child:
        sys.exit(child(a._child))

    gset = yaml.safe_load(GOLDEN_SET.read_text(encoding="utf-8"))
    wanted = [r for r in gset["runs"] if not a.runs or r["name"] in a.runs.split(",")]
    if a.runs and len(wanted) != len(a.runs.split(",")):
        raise SystemExit(f"unknown run name in --runs={a.runs}")
    git = {"head": _git("rev-parse", "HEAD"), "dirty_files": len(_git("status", "--porcelain").splitlines())}
    out = a.out.resolve()
    summary = []
    for run in wanted:
        run_dir = out / run["name"]
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"{run_dir} exists and is not empty — golden captures are never overwritten; "
                             "choose another --out or remove that exact directory yourself")
        run_dir.mkdir(parents=True, exist_ok=True)
        spec = resolve_run(gset, run, run_dir) if a.via == "legacy" else resolve_run_attack(run, run_dir)
        import torch  # parent-side, for provenance only
        spec.update(git=git, torch=torch.__version__, python=platform.python_version(),
                    host=platform.node(), threads=NUM_THREADS, env=DETERMINISM_ENV)
        (run_dir / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        t0 = time.time()
        with open(run_dir / "child.log", "w", encoding="utf-8") as log:
            try:
                proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_child", str(run_dir)],
                                      cwd=PROJECT_ROOT, env={**os.environ, **DETERMINISM_ENV},
                                      stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        spec.update(exit=rc, wall_seconds=round(time.time() - t0, 1))
        (run_dir / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        print(f"[golden] {run['name']:40s} exit={rc!s:7s} {spec['wall_seconds']:8.1f}s -> {run_dir}", flush=True)
        summary.append({"name": run["name"], "exit": rc, "wall_seconds": spec["wall_seconds"]})
    index_path = out / "INDEX.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {"runs": {}}
    index["git"] = git
    index["runs"].update({s["name"]: s for s in summary})
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

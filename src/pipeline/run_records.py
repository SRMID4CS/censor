"""Additive run records (Phase-1 step 5, docs/PHASE1_REFACTOR_PLAN.md §1.6).

Written into the run directory (`<output_dir>/<exp_name>/`) next to the legacy outputs, which stay unchanged:

  legacy_config.yml      byte copy of the `--config` file the run loop consumed (for the Hydra entry this is
                         the flattened temp file, which is otherwise lost)
  cli_args.json          the parsed argparse namespace, before the run loop mutates it
  config.yaml            Hydra entry only: the composed config, resolved
  config.txt             Hydra entry only: the command and overrides that reproduce config.yaml
  target_selection.json  the attacked dataset ids in order, per epoch and experiment; rewritten after each
                         selection, so it survives a run killed without unwinding
  runtime_report.json    status (ok | error | interrupted), exception + traceback, timings, seeds, git commit,
                         library versions, device and determinism settings; written in `finally`

Every method is a pure write: no RNG is drawn, no tensor or config value is changed, and a failure to write a
record is reported on stderr and never masks the run's own result or exception.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "PYTHONHASHSEED", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):           # numpy / torch scalars
        try:
            return obj.item()
        except (TypeError, ValueError, RuntimeError):
            pass
    return repr(obj)


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)                                       # never leave a half-written record


def _git(*args: str) -> str | None:
    # core.autocrlf=true: a Windows checkout (CRLF working tree) read from WSL git otherwise reports every file
    # as modified (measured: 176 vs 4). Harmless on a Linux clone: git skips conversion for CRLF blobs.
    try:
        out = subprocess.run(["git", "-c", "core.autocrlf=true", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
                             timeout=20)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {"commit": commit, "dirty": None if status is None else bool(status),
            "describe": _git("describe", "--tags", "--always", "--dirty") if commit else None}


def environment() -> dict[str, Any]:
    import torch                                                # already imported by the run loop

    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cuda_available": cuda,
        "device_name": torch.cuda.get_device_name(0) if cuda else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch_num_threads": torch.get_num_threads(),
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
    }


class RunRecords:
    """Collects the additive records of one run; see the module docstring for the files."""

    def __init__(self, variant: str, hydra: dict[str, Any] | None = None):
        self.variant = variant
        self.hydra = hydra                     # {"config_yaml": str, "overrides": [str]} from scripts/run_attack.py
        self.run_dir: Path | None = None
        self.config_path: str | None = None
        self.notes: dict[str, Any] = {}
        self.targets: list[dict[str, Any]] = []
        self.true_gradients: list[dict[str, Any]] = []      # V4: sha256 + norm of the true gradient per target
        self.defences: list[dict[str, Any]] = []            # F7: the defence per target (absent = none)
        self.started_at = _now()
        self._t0 = time.time()
        self._finished = False

    # -- writes ------------------------------------------------------------------------------------------
    def _safe(self, what: str, fn, *a) -> None:
        try:
            fn(*a)
        except Exception as exc:               # a record must never change the run's outcome
            print(f"[records] WARNING: could not write {what}: {type(exc).__name__}: {exc}", file=sys.stderr)

    def start(self, run_dir: str | os.PathLike, config_path: str, args: Any) -> None:
        self.run_dir = Path(run_dir)
        self.config_path = str(config_path)
        self._safe("legacy_config.yml", shutil.copyfile, config_path, self.run_dir / "legacy_config.yml")
        self._safe("cli_args.json", _write_json, self.run_dir / "cli_args.json", dict(vars(args)))
        if self.hydra is not None:
            self._safe("config.yaml", (self.run_dir / "config.yaml").write_text,
                       self.hydra["config_yaml"], "utf-8")
            text = "python scripts/run_attack.py " + " ".join(self.hydra["overrides"]) + "\n"
            text += "".join(f"{o}\n" for o in self.hydra["overrides"])
            self._safe("config.txt", (self.run_dir / "config.txt").write_text, text, "utf-8")
        self._write_targets()

    def note(self, **values: Any) -> None:
        self.notes.update(values)

    def add_targets(self, epoch: int, exp_index: int, target_ids: list[int],
                    caption_ids: list[int] | None = None) -> None:
        entry = {"epoch": int(epoch), "exp_index": int(exp_index), "target_ids": [int(t) for t in target_ids]}
        if caption_ids is not None:                          # F9: the dataset id each caption was read from
            entry["caption_ids"] = [int(t) for t in caption_ids]
        self.targets.append(entry)
        self._write_targets()

    def add_defence(self, epoch: int, target_id: Any, info: dict[str, Any]) -> None:
        """F7: the defence applied to the observed gradient of this target (kind, strength, clip, seed, norms)."""
        self.defences.append({"epoch": int(epoch), "target_id": target_id if isinstance(target_id, list)
                              else int(target_id), **info})
        self._write_targets()

    def add_true_gradient(self, epoch: int, target_id: Any, sha256: str, norm: float) -> None:
        """V4 (prep_experiments): the observed true gradient's fingerprint per attacked target (before any defence)."""
        self.true_gradients.append({"epoch": int(epoch), "target_id": target_id if isinstance(target_id, list)
                                    else int(target_id), "sha256": sha256, "norm": float(norm)})
        self._write_targets()

    def _write_targets(self) -> None:
        if self.run_dir is not None:
            self._safe("target_selection.json", _write_json, self.run_dir / "target_selection.json",
                       {"schema_version": SCHEMA_VERSION, "selections": self.targets,
                        "true_gradients": self.true_gradients, "defences": self.defences})

    def finish(self, exc: BaseException | None) -> None:
        """Write runtime_report.json; called once from the run loop's `finally`."""
        if self._finished:
            return
        self._finished = True
        if exc is None:
            status, error = "ok", None
        else:
            status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error"
            error = {"type": type(exc).__name__, "message": str(exc),
                     "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "error": error,
            "variant": self.variant,
            "entry": "hydra" if self.hydra is not None else "legacy",
            "argv": list(sys.argv),
            "config_path": self.config_path,
            "run_dir": str(self.run_dir) if self.run_dir is not None else None,
            "started_at": self.started_at,
            "finished_at": _now(),
            "wall_seconds": round(time.time() - self._t0, 3),
            "pid": os.getpid(),
            "n_selections": len(self.targets),
            "notes": self.notes,
        }
        try:
            import torch
            if torch.cuda.is_available():
                report["cuda_max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        except Exception:
            pass
        try:
            report["git"] = git_state()
            report["environment"] = environment()
        except Exception as e:
            report["environment_error"] = f"{type(e).__name__}: {e}"
        if self.run_dir is None:
            print(f"[records] run directory never created; runtime report ({status}) not written",
                  file=sys.stderr)
            return
        self._safe("runtime_report.json", _write_json, self.run_dir / "runtime_report.json", report)

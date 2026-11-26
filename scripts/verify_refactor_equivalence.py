"""Diff a new capture against the golden baseline; PASS only if every recorded quantity is identical.

Phase-1 gate of docs/REPO_PRACTICES_TRANSFER.md (§1.2, template §11.8). Both directories are produced by
``scripts/capture_golden.py``. A Phase-1 commit is done only when this prints ``RESULT: IDENTICAL``.

Checks per run (each prints one ``[PASS]/[FAIL]/[WARN]`` line; WARN = could not be compared, never a PASS):

  status     same exit code and, if the entry raised, same exception type + message
  config     the YAML the entry read is identical (output_dir excluded; it is the capture location)
  model      same parameter names/order/shapes and sha256 of every parameter and buffer, same seed
  rng        the sequence of RNG-state digests (after model build, before/after every attack) is identical
  g_true     every observed-gradient tensor sha256-identical
  init       every dummy/latent/class-vector initialisation sha256-identical
  loss       same number of closure calls, same tags, every value bit-identical (float.hex);
             on mismatch: first differing call and max|Δ|
  score      every _score_trial value bit-identical
  result     every result row: same name, reconstruction sha256, stats['opt'], label sha256;
             on mismatch: max|Δ| from the saved tensors
  config_m   the reconstructor's effective config identical
  metrics    every CSV under out/ identical cell-by-cell (columns exp_name / output_dir excluded)
  artifacts  every PNG / TXT under out/ byte-identical

A rename map (Phase-1 config/key renames) can be passed with --rename-map JSON {"old.key": "new.key"};
it is applied to the NEW side's config before comparing.

    python scripts/verify_refactor_equivalence.py golden captures/phase0/noise_floor
    python scripts/verify_refactor_equivalence.py golden captures/phase1/<name> --runs G1_joint_biggan_cifar_cwsf
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

IGNORED_CONFIG_KEYS = {"output_dir"}
IGNORED_CSV_COLUMNS = {"exp_name", "output_dir"}
ARTIFACT_SUFFIXES = {".png", ".txt"}


def _load_records(run: Path) -> list[dict]:
    p = run / "records.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _by_kind(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["kind"] == kind]


def _strip_rng(e: dict) -> dict:
    return {k: v for k, v in e.items() if k != "rng"}


def _out_files(run: Path) -> dict[str, Path]:
    """Map run-dir-relative paths with the timestamped experiment folder normalised to '<exp>'."""
    out = run / "out"
    files: dict[str, Path] = {}
    if not out.exists():
        return files
    for p in out.rglob("*"):
        if p.is_file():
            parts = p.relative_to(out).parts
            exp = parts[0]          # '<exp_name>_..._<Mon.DD_HH.MM.SS>' — also embedded in per-row CSV names
            rel = "/".join(("<exp>",) + tuple(s.replace(exp, "<exp>") for s in parts[1:]))
            files[rel] = p
    return files


def _read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return [{k: v for k, v in row.items() if k not in IGNORED_CSV_COLUMNS} for row in csv.DictReader(f)]


def _max_abs_delta(a_dir: Path, b_dir: Path, call: int) -> str:
    try:
        import torch
        ta = torch.load(a_dir / f"recon_{call}.pt")
        tb = torch.load(b_dir / f"recon_{call}.pt")
    except (OSError, RuntimeError) as exc:
        return f"(tensors unavailable: {exc})"
    worst, where = 0.0, None
    for k in ta:
        if k in tb and ta[k].shape == tb[k].shape and ta[k].is_floating_point():
            d = (ta[k].double() - tb[k].double()).abs().max().item()
            if d > worst:
                worst, where = d, k
    return f"max|Δ| = {worst:.3e} at {where}"


def compare_run(g: Path, n: Path, rename: dict[str, str]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    def check(name: str, ok: bool | None, detail: str) -> None:
        rows.append(("PASS" if ok else "WARN" if ok is None else "FAIL", name, detail))

    gs = json.loads((g / "spec.json").read_text(encoding="utf-8"))
    ns = json.loads((n / "spec.json").read_text(encoding="utf-8")) if (n / "spec.json").exists() else {}
    ge, ne = _load_records(g), _load_records(n)

    gx, nx = _by_kind(ge, "exception"), _by_kind(ne, "exception")
    same_exc = [(e["type"], e["message"]) for e in gx] == [(e["type"], e["message"]) for e in nx]
    check("status", gs.get("exit") == ns.get("exit") and same_exc,
          f"exit {gs.get('exit')} vs {ns.get('exit')}" + (f"; golden raised {gx[0]['type']}: {gx[0]['message'][:80]}" if gx else ""))

    def cfg(run: Path, ren: dict[str, str]) -> dict:
        with open(run / "config.yml") as f:
            c = yaml.load(f, Loader=yaml.FullLoader)
        for old, new in ren.items():
            if new in c:
                c[old] = c.pop(new)
        return {k: v for k, v in c.items() if k not in IGNORED_CONFIG_KEYS}
    gc, nc = cfg(g, {}), cfg(n, rename)
    diff = sorted(k for k in set(gc) | set(nc) if gc.get(k) != nc.get(k))
    check("config", not diff, "resolved values identical" if not diff else f"{len(diff)} key(s) differ: {diff[:8]}")

    gm, nm = _by_kind(ge, "model"), _by_kind(ne, "model")
    if not gm:
        check("model", None, "no model event in golden")
    else:
        bad = [i for i, (a, b) in enumerate(zip(gm, nm)) if _strip_rng(a) != _strip_rng(b)]
        ok = len(gm) == len(nm) and not bad
        detail = f"{len(gm[0]['params'])} params + {len(gm[0]['buffers'])} buffers identical"
        if not ok and nm:
            pa = {p[0]: p[1] for p in gm[0]["params"]}
            pb = {p[0]: p[1] for p in nm[0]["params"]}
            order = [p[0] for p in gm[0]["params"]] == [p[0] for p in nm[0]["params"]]
            first = next((k for k in pa if pa.get(k) != pb.get(k)), None)
            detail = f"order {'same' if order else 'DIFFERS'}; first differing param: {first}"
        check("model", ok, detail)

    grng = [e["rng"] for e in ge if "rng" in e]
    nrng = [e["rng"] for e in ne if "rng" in e]
    first = next((i for i, (a, b) in enumerate(zip(grng, nrng)) if a != b), None)
    check("rng", grng == nrng, f"{len(grng)} state digests identical" if grng == nrng else
          f"first differing digest #{first} (of {len(grng)} vs {len(nrng)})")

    for kind, label in (("g_true", "g_true"), ("init", "init"), ("config_m", "config_m")):
        a, b = [_strip_rng(e) for e in _by_kind(ge, kind)], [_strip_rng(e) for e in _by_kind(ne, kind)]
        if kind == "g_true":
            n_t = sum(len(e["tensors"]) for e in a)
            detail = f"{n_t} tensors sha256-identical over {len(a)} attack(s)"
        else:
            detail = f"{len(a)} record(s) identical"
        if a != b:
            idx = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            detail = f"record #{idx} differs ({len(a)} vs {len(b)} records)"
        check(label, a == b if a else (None if not b else False), detail if a or b else "nothing recorded")

    for kind in ("loss", "score"):
        a, b = _by_kind(ge, kind), _by_kind(ne, kind)
        if not a and not b:
            check(kind, None, "nothing recorded")
            continue
        idx = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        ok = len(a) == len(b) and idx is None
        if ok:
            detail = f"{len(a)} values bit-identical"
        else:
            i = idx if idx is not None else min(len(a), len(b))
            try:
                d = abs(float.fromhex(a[i]["v"]) - float.fromhex(b[i]["v"]))
                dd = f", |Δ| = {d:.3e}"
            except (IndexError, ValueError, KeyError):
                dd = ""
            detail = f"first difference at call #{i} ({len(a)} vs {len(b)} calls{dd})"
        check(kind, ok, detail)

    ra, rb = _by_kind(ge, "result"), _by_kind(ne, "result")
    ra_s, rb_s = [_strip_rng(e) for e in ra], [_strip_rng(e) for e in rb]
    if ra_s == rb_s:
        check("result", True if ra else None, f"{sum(len(e['rows']) for e in ra)} result rows identical" if ra else "no result recorded")
    else:
        call = next((i for i, (x, y) in enumerate(zip(ra_s, rb_s)) if x != y), 0)
        check("result", False, f"attack #{call} differs; {_max_abs_delta(g, n, call)}")

    gf, nf = _out_files(g), _out_files(n)
    csvs = sorted(k for k in gf if k.endswith(".csv"))
    bad = [k for k in csvs if k not in nf or _read_csv(gf[k]) != _read_csv(nf[k])]
    missing = sorted(k for k in nf if k.endswith(".csv") and k not in gf)
    check("metrics", not bad and not missing,
          f"{len(csvs)} CSV file(s) identical" if not bad and not missing else f"differ: {bad[:5]} new-only: {missing[:5]}")

    arts = sorted(k for k in gf if Path(k).suffix in ARTIFACT_SUFFIXES)
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k in arts if k not in nf or h(gf[k]) != h(nf[k])]
    check("artifacts", not bad, f"{len(arts)} PNG/TXT file(s) byte-identical" if not bad else f"{len(bad)} differ, e.g. {bad[:4]}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--runs", default="", help="comma-separated run names (default: every run in golden)")
    ap.add_argument("--rename-map", type=Path, default=None)
    a = ap.parse_args()
    rename = json.loads(a.rename_map.read_text(encoding="utf-8")) if a.rename_map else {}
    runs = sorted(p.name for p in a.golden.iterdir() if (p / "spec.json").exists())
    if a.runs:
        runs = [r for r in runs if r in a.runs.split(",")]
    n_ok = 0
    for r in runs:
        print(f"[equiv] golden={a.golden / r}  new={a.new / r}")
        if not (a.new / r / "spec.json").exists():
            print("[FAIL] status     run missing on the new side")
            continue
        rows = compare_run(a.golden / r, a.new / r, rename)
        for status, name, detail in rows:
            print(f"[{status}] {name:10s} {detail}")
        run_ok = all(s != "FAIL" for s, _, _ in rows)
        n_ok += run_ok
        print(f"  -> {'IDENTICAL' if run_ok else 'DIFFERENT'}\n")
    verdict = "IDENTICAL" if n_ok == len(runs) and runs else "DIFFERENT"
    print(f"RESULT: {verdict} ({n_ok}/{len(runs)} runs)")
    sys.exit(0 if verdict == "IDENTICAL" else 1)


if __name__ == "__main__":
    main()

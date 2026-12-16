"""Expand an experiment definition into its job manifest (prep_experiments B4).

    python scripts/exp/plan.py --exp S0            # -> experiments/manifests/S0.csv, one row per (cell, target, seed)
    python scripts/exp/plan.py --exp S0 --dry      # print the counts only
    python scripts/exp/plan.py --check X02 X13     # recompute the keys, compare with the committed manifests (no write)
    python scripts/exp/plan.py --check all         # every manifest: a code change must not move a planned key

Each row carries the run key (common.run_key: resolved config + target + seed + CODE_VERSION). A job whose key already
exists in another manifest is the same run: run_one.py runs it once and every experiment reads that result.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--check", nargs="+", metavar="XID")
    a = ap.parse_args()
    if a.check:
        sys.exit(check(a.check))
    if not a.exp:
        ap.error("--exp or --check is required")
    from src.version import CODE_VERSION
    d = common.load_def(a.exp)
    jobs = common.expand(d)
    cache: dict[tuple, str] = {}
    for j in jobs:
        sig = tuple(j["overrides"])
        if sig not in cache:
            flat, argv, variant = common.resolve(j["overrides"])
            steps = flat.get("steps") or []
            if flat.get("img_recon_method") == "GAN_based" and len(set(steps)) > 1:   # D2 / F8: DCBA is dropped
                raise ValueError(f"{a.exp} cell {j['cell']}: non-uniform GAN steps {steps} (DCBA was dropped, D2); "
                                 "use attack.flat.dcba.total=<n> with mode uniform")
            batch = int(flat.get("num_images") or 1)
            if batch > 1:   # F10: the run loop reads target_id + k * target_id_increment, k < B
                ids = common.target_ids(d["targets"])
                steps_ = {b - a_ for a_, b in zip(ids, ids[1:])}
                if steps_ != {int(flat["target_id_increment"])}:
                    raise ValueError(f"{a.exp} cell {j['cell']}: batch of {batch} needs target ids spaced by "
                                     f"target_id_increment={flat['target_id_increment']}, got steps {sorted(steps_)}")
            cache[sig] = common.run_key(flat, argv, variant)
        j["run_key"] = cache[sig]
        j["code_version"] = CODE_VERSION
    keys = [j["run_key"] for j in jobs]
    dup = [k for k, n in collections.Counter(keys).items() if n > 1]
    shared = {}
    for p in sorted(common.MANIFESTS.glob("*.csv")):
        if p.stem == a.exp:
            continue
        other = {r["run_key"] for r in common.read_manifest(p.stem)}
        n = len(set(keys) & other)
        if n:
            shared[p.stem] = n
    print(f"[plan] {a.exp}: {len(jobs)} jobs, {len(set(keys))} distinct run keys"
          + (f" ({len(dup)} keys repeated inside the def)" if dup else "")
          + (f"; shared with {shared}" if shared else ""))
    for axis in d.get("axes", {}):
        print(f"[plan]   {axis}: {list(d['axes'][axis])}")
    if not a.dry:
        print(f"[plan] wrote {common.write_manifest(a.exp, jobs)}")


def check(xids: list[str]) -> int:
    """Recompute every job's key from its definition and compare with the committed manifest (exit code 1 if any
    differs). Used before a code change reaches machines that run planned keys (run_one.py refuses a moved key)."""
    if xids == ["all"]:
        xids = sorted(p.stem for p in common.MANIFESTS.glob("*.csv"))
    from src.version import CODE_VERSION
    bad = 0
    for xid in xids:
        versions = sorted({r.get("code_version") for r in common.read_manifest(xid)})
        if CODE_VERSION not in versions:   # planned under an older code version: its keys differ by design
            print(f"[check] {xid}: planned at {versions}, not the current {CODE_VERSION}: skipped (historic)")
            continue
        cell_s = lambda c: c if isinstance(c, str) else json.dumps(c, sort_keys=True)
        old = {(r["xid"], cell_s(r["cell"]), str(r["target_id"]), str(r["seed"])): r["run_key"]
               for r in common.read_manifest(xid)}
        jobs = common.expand(common.load_def(xid))
        cache, new = {}, {}
        for j in jobs:
            sig = tuple(j["overrides"])
            if sig not in cache:
                cache[sig] = common.run_key(*common.resolve(j["overrides"]))
            new[(j["xid"], json.dumps(j["cell"], sort_keys=True), str(j["target_id"]), str(j["seed"]))] = cache[sig]
        moved = [k for k in old if new.get(k) != old[k]]
        extra = [k for k in new if k not in old]
        bad += bool(moved or extra)
        print(f"[check] {xid}: {len(old)} planned, {len(moved)} moved / missing, {len(extra)} not in the manifest"
              + (f"  e.g. {moved[:1] or extra[:1]}" if moved or extra else "  OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    main()

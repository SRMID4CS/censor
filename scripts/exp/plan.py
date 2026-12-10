"""Expand an experiment definition into its job manifest (prep_experiments B4).

    python scripts/exp/plan.py --exp S0            # -> experiments/manifests/S0.csv, one row per (cell, target, seed)
    python scripts/exp/plan.py --exp S0 --dry      # print the counts only

Each row carries the run key (common.run_key: resolved config + target + seed + CODE_VERSION). A job whose key already
exists in another manifest is the same run: run_one.py runs it once and every experiment reads that result.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()

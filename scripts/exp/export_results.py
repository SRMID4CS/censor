"""Pack the SMALL files of a machine's runs into one archive, to carry to the personal laptop (run ON the machine;
for alpha / beta / gamma scripts/exp/fetch_results.ps1 on the school laptop runs it and copies the archive).

    python scripts/exp/export_results.py --machine cyberserver1                 # every run
    python scripts/exp/export_results.py --machine cyberserver1 --exp S0        # one experiment's keys

Writes ~/censor_export/<machine>_<YYYYmmdd-HHMM>[_<XID>].tar.gz with, per run key: DONE / FAILED / RUNNING, job.json,
export/ (result.json + gt / final / es PNGs, ~0.2 MB per job), and the env locks. Heavy files stay on the machine.
Then, on the school laptop (PowerShell, one line):
    scp <you>@cyberserver1head.csit.local:censor_export/<file> $HOME\\Downloads\\
and on the personal laptop:  python scripts/exp/import_results.py <file>
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

KEEP = ("DONE", "FAILED", "RUNNING", "job.json")


def files_to_export(runs: Path, keys: set[str] | None) -> list[tuple[Path, str]]:
    out = []
    for d in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.exists() else []:
        if keys is not None and d.name not in keys:
            continue
        for name in KEEP:
            if (d / name).exists():
                out.append((d / name, f"runs/{d.name}/{name}"))
        if (d / "export").is_dir():
            for f in sorted((d / "export").iterdir()):
                if f.is_file():
                    out.append((f, f"runs/{d.name}/export/{f.name}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True); ap.add_argument("--exp")
    ap.add_argument("--out", default="~/censor_export")
    a = ap.parse_args()
    prof = common.machine(a.machine, need=("output_root",))
    runs = common.runs_root(prof)
    keys = {r["run_key"] for r in common.read_manifest(a.exp)} if a.exp else None
    items = files_to_export(runs, keys)
    lock_dir = runs.parent / "env_lock"
    items += [(f, f"env_lock/{f.name}") for f in sorted(lock_dir.glob("*.txt"))] if lock_dir.exists() else []
    out = Path(os.path.expanduser(a.out)); out.mkdir(parents=True, exist_ok=True)
    name = f"{a.machine}_{time.strftime('%Y%m%d-%H%M')}" + (f"_{a.exp}" if a.exp else "") + ".tar.gz"
    with tarfile.open(out / name, "w:gz") as tar:
        for src, arc in items:
            tar.add(str(src), arcname=f"{a.machine}/{arc}")
    n_res = sum(1 for _, arc in items if arc.endswith("export/result.json"))
    n_keys = len({arc.split("/")[1] for _, arc in items if arc.startswith("runs/")})
    print(f"[export] {out / name}: {n_keys} run keys, {n_res} results, {(out / name).stat().st_size / 1e6:.2f} MB")
    home = Path.home()
    remote = str((out / name).relative_to(home)) if (out / name).is_relative_to(home) else str(out / name)
    print(f"[export] school laptop (PowerShell):  scp <ssh alias of {a.machine}>:{remote} $HOME\\Downloads\\")
    print(f"[export] personal laptop:              python scripts/exp/import_results.py <path>/{name}")


if __name__ == "__main__":
    main()

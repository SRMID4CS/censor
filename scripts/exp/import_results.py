"""Merge export archives (export_results.py, made on a machine; scripts/exp/fetch_results.ps1 brings them to the
school laptop) into results/runs/<machine>/, then rebuild results/registry.csv (run on the personal laptop).

    python scripts/exp/import_results.py ~/Downloads/cyberserver1_20261215-0900_S0.tar.gz
    python scripts/exp/import_results.py /mnt/c/Users/<user>/Downloads/censor_results --aggregate X02 X13
                                                   # every *.tar.gz in the folder, oldest first, then aggregate.py
    python scripts/exp/import_results.py <file> --no-collect

Per run key the archive's copy wins, unless the local copy is DONE and the archive's is not (an older export
imported after a newer one changes nothing). Only the expected layout is accepted
(<machine>/runs/<key>/{DONE,FAILED,RUNNING,job.json,export/<file>} and <machine>/env_lock/<file>); anything else in
the archive is refused before a single file is written. Importing the same archive twice is a no-op.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

KEY = r"[0-9a-f]{16}"
NAME = r"[A-Za-z0-9_.-]+"
OK = [re.compile(rf"^({NAME})/runs/({KEY})/(DONE|FAILED|RUNNING|job\.json)$"),
      re.compile(rf"^({NAME})/runs/({KEY})/export/({NAME})$"),
      re.compile(rf"^({NAME})/env_lock/({NAME})$")]
RANK = {"DONE": 3, "FAILED": 2, "RUNNING": 1, None: 0}


def marker(names: set[str]) -> str | None:
    return next((m for m in ("DONE", "FAILED", "RUNNING") if m in names), None)


def archives(paths: list[str]) -> list[Path]:
    """Files as given; a folder = its *.tar.gz, in name order (export names end in the time, so oldest first)."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(p.glob("*.tar.gz"))
        elif p.is_file():
            out.append(p)
        else:
            sys.exit(f"[import] not found: {p}")
    if not out:
        sys.exit(f"[import] no *.tar.gz in {paths}")
    return out


def import_one(archive: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if not m.isdir()]
        bad = [m.name for m in members if not m.isfile() or not any(p.match(m.name) for p in OK)]
        if bad:
            sys.exit(f"[import] REFUSED: unexpected entries in {archive}: {bad[:5]}")
        machines = {m.name.split("/")[0] for m in members}
        if len(machines) != 1:
            sys.exit(f"[import] REFUSED: one machine per archive, found {sorted(machines)}")
        mach = machines.pop()
        dest = common.RESULTS / "runs" / mach
        by_key: dict[str, list[tarfile.TarInfo]] = {}
        locks = []
        for m in members:
            parts = m.name.split("/")
            (by_key.setdefault(parts[2], []) if parts[1] == "runs" else locks).append(m)
        stats = {"new": 0, "updated": 0, "kept_local": 0, "same": 0}
        for key, ms in sorted(by_key.items()):
            arc_state = marker({m.name.split("/")[-1] for m in ms if m.name.count("/") == 3})
            kdir = dest / key
            loc_state = marker({p.name for p in kdir.iterdir()}) if kdir.exists() else None
            if loc_state == "DONE" and arc_state != "DONE":
                stats["kept_local"] += 1
                continue
            if kdir.exists() and arc_state == loc_state == "DONE":
                old = (kdir / "DONE").read_bytes()
                new = tar.extractfile(next(m for m in ms if m.name.endswith("/DONE"))).read()
                if old == new:
                    stats["same"] += 1
                    continue
            stats["updated" if kdir.exists() else "new"] += 1
            for m in ms:
                rel = Path(*m.name.split("/")[2:])
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(m).read())
            for mk in ("DONE", "FAILED", "RUNNING"):                 # markers the archive no longer has
                if mk != arc_state and (kdir / mk).exists():
                    (kdir / mk).unlink()
        ld = common.RESULTS / "env_lock"; ld.mkdir(parents=True, exist_ok=True)
        for m in locks:
            (ld / m.name.split("/")[-1]).write_bytes(tar.extractfile(m).read())
    print(f"[import] {archive} -> results/runs/{mach}/: {stats}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", nargs="+", help="archive files and / or folders holding them")
    ap.add_argument("--no-collect", action="store_true")
    ap.add_argument("--aggregate", nargs="+", metavar="XID", help="then run aggregate.py --exp XID for each")
    a = ap.parse_args()
    for arch in archives(a.archive):
        import_one(arch)
    if a.no_collect:
        return
    here = Path(__file__).parent
    subprocess.run([sys.executable, str(here / "collect.py")], check=True)
    for xid in a.aggregate or []:
        subprocess.run([sys.executable, str(here / "aggregate.py"), "--exp", xid], check=True)


if __name__ == "__main__":
    main()

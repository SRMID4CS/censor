"""DP clip norm C per victim x dataset (prep_experiments Phase C, F7; owner D6).

    python scripts/exp/defence_calibrate.py --machine laptop --model fedcola_d6 --targets coco_mm flickr30k_mm cifar100_mm

For each dataset: one run of scripts/run_attack.py with `true_gradient_only: true` on the PROXY ids
(configs/proxy_targets.yaml): the victim's true gradient per id is computed and its norm recorded (target_selection.json),
no attack runs (seconds). C = the median norm -> configs/defence/dp_clip.yaml[<--model_name>][<dataset>], which
`defence_clip: auto` reads at compose time (src/config/legacy.py:resolve_defence_clip), so C enters every dp_gauss run
key. Same victim as every paper run (phase2_defaults: seed 0). Outputs of the probe runs: captures/prep/defence_calib/.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import yaml  # noqa: E402

DP_CLIP = common.REPO / "configs" / "defence" / "dp_clip.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--model", required=True, help="model preset, e.g. fedcola_d6")
    ap.add_argument("--targets", nargs="+", required=True, help="targets presets, e.g. coco_mm")
    a = ap.parse_args()
    prof = common.machine(a.machine, need=("data_root", "assets", "paths_preset"))
    proxy = yaml.safe_load(common.PROXY_TARGETS.read_text())
    table = (yaml.safe_load(DP_CLIP.read_text()) if DP_CLIP.is_file() else None) or {}
    for tg in a.targets:
        out = common.REPO / "captures" / "prep" / "defence_calib" / f"{a.model}_{tg}_{time.strftime('%Y%m%d-%H%M%S')}"
        out.mkdir(parents=True)
        ov = [f"model={a.model}", f"targets={tg}", "attack=gifd", "attack.flat.true_gradient_only=true",
              "attack.flat.trace_every=0", f"targets.flat.target_id={proxy['first']}",
              f"targets.flat.target_id_increment={proxy['increment']}", f"targets.flat.num_exp={proxy['n']}"]
        flat, argv, _ = common.resolve(ov)
        name = argv[argv.index("--model_name") + 1]
        env = common.machine_env(prof)
        env["CENSOR_OUTPUT_ROOT"] = str(out)
        cmd = [sys.executable, "scripts/run_attack.py", f"paths={prof['paths_preset']}", *ov]
        with open(out / "run.log", "w") as log:
            rc = subprocess.run(cmd, cwd=common.REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        sel = list(out.glob("*/target_selection.json"))
        if rc != 0 or len(sel) != 1:
            sys.exit(f"[calib] {tg}: probe failed (exit {rc}); see {out / 'run.log'}")
        norms = [g["norm"] for g in json.loads(sel[0].read_text())["true_gradients"]]
        c = statistics.median(norms)
        table.setdefault(name, {})[flat["dataset"]] = float(c)
        print(f"[calib] {name} {flat['dataset']}: norms {[round(n, 4) for n in norms]} -> C = {c:.6g}")
    DP_CLIP.parent.mkdir(parents=True, exist_ok=True)
    DP_CLIP.write_text("# dp_gauss clip norm C = median true-gradient norm over the proxy ids (configs/proxy_targets.yaml),\n"
                       "# per victim (--model_name) and dataset. Written by scripts/exp/defence_calibrate.py; read by\n"
                       "# defence_clip: auto (src/config/legacy.py). Changing a value changes the dp_gauss run keys.\n"
                       + yaml.safe_dump(table, sort_keys=True))
    print(f"[calib] wrote {DP_CLIP}")


if __name__ == "__main__":
    main()

"""X01 analysis: where does each attack stop improving, and do restarts pay? (prep_experiments §5 X01, Phase D)

    python scripts/exp/convergence.py --exp X01 [--registry results/registry.csv] [--delta 0.01]

Reads the true-image trace of every finished X01 job (results/runs/<machine>/<key>/export/trace.jsonl.gz; image-side
lines with lpips_vgg, every `trace_eval_every` steps) and writes, to results/agg/:
  X01_convergence.csv   per job and restart: final LPIPS, the first step within `delta` of that restart's best LPIPS
                        (t_conv), seconds per step; per job: best-of-restarts gain over the mean single restart
  X01_convergence.png   LPIPS vs step per attack (mean over restarts), one line per dataset
  X01_budget.proposed.yaml  a PROPOSAL in configs/budget/ layout: per attack, the max t_conv over datasets rounded up
                        (GAN: to a multiple of 13 x 100, GIFD's uniform layers), restarts 1 when best-of-N gains < delta.
The owner reviews it and saves the chosen values as configs/budget/calibrated.yaml (EXPERIMENTS.md, X01).
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

GAN = {"gifd", "gifd_mmgia", "cwf", "cwsf", "cxgia"}


def t_conv(series, delta):
    """First step t whose LPIPS is within `delta` of the series' minimum. series = [(t, lpips)] sorted by t."""
    best = min(v for _, v in series)
    return next(t for t, v in series if v <= best + delta)


def read_trace(path):
    """{restart: [(t, lpips)]} from the image-side evaluation lines, and the last line's (t, wall)."""
    out, last = collections.defaultdict(list), (0, 0.0)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            last = (r["t"], r["wall"])
            if r.get("side") == "img" and "lpips_vgg" in r:
                out[r["restart"]].append((r["t"], r["lpips_vgg"]))
    return {k: sorted(v) for k, v in out.items()}, last


def round_budget(steps, attack):
    unit = 1300 if attack in GAN else 1000           # GAN: 13 layers x 100 steps (uniform GIFD layers)
    return int(math.ceil(max(steps, 1) / unit) * unit)


def propose(jobs, delta):
    """jobs: [{attack, t_conv: [..per restart], gain}] -> {attack: {'steps': n, 'restarts': r}}."""
    by = collections.defaultdict(list)
    for j in jobs:
        by[j["attack"]].append(j)
    out = {}
    for a, js in by.items():
        steps = round_budget(max(max(j["t_conv"]) for j in js), a)
        gain = max(j["gain"] for j in js)
        out[a] = {"steps": steps, "restarts": 1 if gain < delta else 4, "max_gain": round(gain, 4)}
    return out


def budget_yaml(prop):
    lines = ["# PROPOSED by scripts/exp/convergence.py --exp X01; the owner edits and saves it as calibrated.yaml",
             "# (keep the layout of configs/budget/full.yaml; restarts 1 when best-of-N gained < delta LPIPS)"]
    for a, p in sorted(prop.items()):
        if a in GAN:
            ov = [f"attack.flat.dcba.total={p['steps']}", f"attack.flat.restarts={p['restarts']}"]
        else:
            ov = [f"attack.budget.img_max_iterations={p['steps']}", f"attack.budget.txt_max_iterations={p['steps']}",
                  f"attack.flat.restarts={p['restarts']}"]
        lines.append(f"{a + ':':12s}[{', '.join(ov)}]   # best-of-restarts gain {p['max_gain']}")
    return "\n".join(lines) + "\n"


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    colors = {"Coco": "#257de0", "Flickr30k": "#f47230", "CIFAR100_MM": "#00b894"}   # categorical slots 1-3
    attacks = sorted({a for a, _ in curves})
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.2 * len(attacks), 3.2), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], attacks):
        for (aa, ds), pts in sorted(curves.items()):
            if aa == a:
                ax.plot([t for t, _ in pts], [v for _, v in pts], color=colors.get(ds, ink2), lw=2, label=ds)
        ax.set_title(a, loc="left", color=ink, fontsize=11)
        ax.grid(color=grid, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=ink2, labelsize=9); ax.set_xlabel("step", color=ink2)
    axes[0][0].set_ylabel("LPIPS-VGG (mean over restarts)", color=ink2)
    axes[0][-1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="X01")
    ap.add_argument("--registry", default=str(common.RESULTS / "registry.csv"))
    ap.add_argument("--delta", type=float, default=0.01, help="LPIPS tolerance for t_conv and for 'restarts pay'")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.registry, encoding="utf-8"))
            if a.exp in r["xids"].split(";") and r["status"] == "ok"]
    if not rows:
        sys.exit(f"[conv] no finished {a.exp} rows in {a.registry}")
    out_rows, jobs, curves = [], [], {}
    for r in rows:
        tr = list((common.RESULTS / "runs").glob(f"*/{r['run_key']}/export/trace.jsonl.gz"))
        if not tr:
            print(f"[conv] {r['run_key']}: no trace (skipped)"); continue
        series, (t_last, wall_last) = read_trace(tr[0])
        if not series:
            print(f"[conv] {r['run_key']}: trace has no evaluation lines (trace_eval_every 0?)"); continue
        finals = {k: v[-1][1] for k, v in series.items()}
        tc = {k: t_conv(v, a.delta) for k, v in series.items()}
        best_of = float(r["lpips_vgg"])
        gain = statistics.fmean(finals.values()) - best_of
        sps = wall_last / max(t_last, 1) / max(len(series), 1)
        attack = json.loads(r["cell"]).get("attack")
        jobs.append({"attack": attack, "t_conv": list(tc.values()), "gain": gain})
        for k in series:
            out_rows.append({"run_key": r["run_key"], "attack": attack, "dataset": r["dataset"], "target_id": r["target_id"],
                             "restart": k, "final_lpips": finals[k], "t_conv": tc[k], "best_of_lpips": best_of,
                             "best_of_gain": round(gain, 5), "sec_per_step_per_restart": round(sps, 4)})
        ts = sorted({t for v in series.values() for t, _ in v})
        curves[(attack, r["dataset"])] = [(t, statistics.fmean(dict(v).get(t, v[-1][1]) for v in series.values()))
                                          for t in ts]
    out = common.RESULTS / "agg"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.exp}_convergence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    plot(curves, out / f"{a.exp}_convergence.png")
    prop = propose(jobs, a.delta)
    (out / f"{a.exp}_budget.proposed.yaml").write_text(budget_yaml(prop))
    for at, p in sorted(prop.items()):
        print(f"[conv] {at:11s} steps {p['steps']:6d}  restarts {p['restarts']}  (best-of gain {p['max_gain']})")
    print(f"[conv] wrote {out / (a.exp + '_convergence.csv')}, .png, {a.exp}_budget.proposed.yaml")


if __name__ == "__main__":
    main()

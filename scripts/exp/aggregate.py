"""Per-cell statistics and paired tests for one experiment (prep_experiments B8).

    python scripts/exp/aggregate.py --exp S0          # -> results/agg/S0_cells.csv, results/agg/S0_compare.csv
    python scripts/exp/aggregate.py --exp S0 --registry results/registry_cyberserver1.csv --out-dir results/agg_local
                                                      # ON the cluster: a quick look at its own runs (untracked output)

cells:    per cell (one combination of axis levels): n targets, mean, sd and a bootstrap 95 % CI (2000 resamples,
          seed 0) of each metric; GPU types and code versions present.
compare:  for each `compare` entry of the definition (level vs reference on one axis), the jobs are matched on every
          other axis + target + seed; paired Wilcoxon signed-rank test, mean paired difference, win rate (the fraction
          of matched targets where the level is better; LPIPS lower = better).
Refuses: a cell mixing code versions; a matched pair whose true gradients differ (same GPU type: sha256; different
GPU types: norm, relative 1e-3) — the methods did not attack the same thing (V4). Warns: a cell mixing GPU types.
B55: a `compare` entry whose axis changes the victim's gradient BY DESIGN (a different victim model, R0; a different
victim caption, X11 `pairing: unrelated`) sets `same_gradient: false`: V4 is skipped for that entry only, and its rows
carry `same_gradient = False` (every other row True) so a table can label them. The pairs still share every other axis,
the target id and the seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

METRICS = {"lpips_vgg": "min", "lpips_alex": "min", "psnr": "max", "ssim": "max", "text_bleu": "max",
           "text_rouge1": "max"}


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load(xid: str, reg_path: Path | None = None) -> tuple[dict, pd.DataFrame]:
    d = common.load_def(xid)
    man = pd.DataFrame(common.read_manifest(xid))
    reg_path = reg_path or common.RESULTS / "registry.csv"
    if not reg_path.exists():
        sys.exit(f"{reg_path} missing: import / sync results first (import_results.py or sync_back.sh run collect.py)")
    reg = pd.read_csv(reg_path)
    df = man[["run_key", "cell", "target_id", "seed"]].merge(reg.drop(columns=["target_id", "seed", "cell"]),
                                                            on="run_key", how="inner")
    for axis in d.get("axes", {}):
        df[axis] = df["cell"].map(lambda c, a=axis: c[a])
    return d, df


def cells(d: dict, df: pd.DataFrame) -> pd.DataFrame:
    axes = list(d.get("axes", {}))
    out = []
    for key, g in df.groupby(axes, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        if g["code_version"].nunique() > 1:
            raise SystemExit(f"[aggregate] REFUSED: cell {dict(zip(axes, key))} mixes code versions "
                             f"{sorted(g['code_version'].unique())}")
        if g["gpu"].nunique() > 1:
            print(f"[aggregate] warning: cell {dict(zip(axes, key))} mixes GPU types {sorted(g['gpu'].unique())}")
        row = {**dict(zip(axes, key)), "n": len(g), "gpus": ";".join(sorted(g["gpu"].astype(str).unique())),
               "code_version": g["code_version"].iloc[0]}
        for m in METRICS:
            x = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy()
            lo, hi = boot_ci(x)
            row.update({f"{m}_mean": x.mean() if len(x) else np.nan, f"{m}_sd": x.std(ddof=1) if len(x) > 1 else np.nan,
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def compare(d: dict, df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    axes = list(d.get("axes", {}))
    out = []
    for c in d.get("compare", []) or []:
        ax, lv, ref = c["axis"], c["level"], c["reference"]
        same = c.get("same_gradient", True)                  # B55: false = the axis changes the true gradient by design
        if not isinstance(same, bool):
            raise SystemExit(f"[aggregate] compare {lv} vs {ref}: same_gradient={same!r} must be true or false")
        others = [a for a in axes if a != ax]
        A = df[df[ax] == lv].set_index(others + ["target_id", "seed"])
        B = df[df[ax] == ref].set_index(others + ["target_id", "seed"])
        both = A.index.intersection(B.index)
        for idx in (both if same else []):                   # V4: the pair attacked the same true gradient
            a, b = A.loc[idx], B.loc[idx]
            same_gpu = a["gpu"] == b["gpu"]
            if same_gpu and a["tg_sha256"] != b["tg_sha256"]:
                raise SystemExit(f"[aggregate] REFUSED: {lv} vs {ref} at {idx}: true-gradient sha256 differs on the "
                                 f"same GPU type ({a['run_key']} vs {b['run_key']})")
            if not same_gpu and abs(a["tg_norm"] - b["tg_norm"]) > 1e-3 * abs(b["tg_norm"]):
                raise SystemExit(f"[aggregate] REFUSED: {lv} vs {ref} at {idx}: true-gradient norms differ "
                                 f"({a['tg_norm']} vs {b['tg_norm']})")
        groups = [()] if not others else sorted({i[:len(others)] for i in both})
        for gkey in groups:
            sel = [i for i in both if i[:len(others)] == gkey]
            row = {"axis": ax, "level": lv, "reference": ref, **dict(zip(others, gkey)), "n_pairs": len(sel),
                   "same_gradient": same}
            for m, better in METRICS.items():
                x = pd.to_numeric(A.loc[sel, m], errors="coerce").to_numpy(dtype=float)
                y = pd.to_numeric(B.loc[sel, m], errors="coerce").to_numpy(dtype=float)
                ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
                diff = x - y
                if len(diff) == 0 or np.allclose(diff, 0):
                    p = float("nan") if len(diff) == 0 else 1.0
                else:
                    p = float(wilcoxon(x, y, zero_method="wilcox").pvalue)
                win = (diff < 0) if better == "min" else (diff > 0)
                row.update({f"{m}_diff": diff.mean() if len(diff) else np.nan, f"{m}_p": p,
                            f"{m}_win": win.mean() if len(diff) else np.nan})
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--registry", type=Path, help="default results/registry.csv")
    ap.add_argument("--out-dir", type=Path, help="default results/agg")
    a = ap.parse_args()
    d, df = load(a.exp, a.registry)
    if df.empty:
        sys.exit(f"[aggregate] no finished jobs of {a.exp} in results/registry.csv")
    od = a.out_dir or common.RESULTS / "agg"; od.mkdir(parents=True, exist_ok=True)
    c = cells(d, df); c.to_csv(od / f"{a.exp}_cells.csv", index=False)
    k = compare(d, df); k.to_csv(od / f"{a.exp}_compare.csv", index=False)
    for c_ in d.get("compare", []) or []:
        if c_.get("same_gradient", True) is False:
            print(f"[aggregate] note: {c_['level']} vs {c_['reference']} on '{c_['axis']}': different true gradients by "
                  "design (same_gradient: false, B55); V4 skipped, rows labelled")
    print(f"[aggregate] {a.exp}: {len(df)} jobs in {len(c)} cells -> {od}/{a.exp}_cells.csv; "
          f"{len(k)} paired comparisons -> {od}/{a.exp}_compare.csv")
    show = [x for x in list(d.get("axes", {})) + ["n", "lpips_vgg_mean", "lpips_vgg_sd", "psnr_mean", "ssim_mean"]]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(c[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

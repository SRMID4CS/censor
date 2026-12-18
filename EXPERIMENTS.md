# Experiments — the runbook (CXGIA revision)

Follow this file line by line. Each experiment of `docs/prep_experiments.md` §5 has one section in the same template.
Definitions live in `experiments/defs/<XID>.yaml`; the tools in `scripts/exp/`; the reasons in the phase reports
(`docs/reviews/prep_phase{A,B,C}_REPORT.md`). The pre-revision run plan, with the §3.0 λ tuning record, is
`docs/EXPERIMENTS_v1.md`.

**Rules.**
- One source of truth: budgets (`configs/budget/`), targets (`configs/eval_targets.yaml`, `configs/proxy_targets.yaml`),
  λ and switches (`configs/attack/`), subsets (`configs/msgi/`) and seeds (defs). Scripts never hard-code them.
- Plan on the personal laptop and commit the manifest; machines only `git pull`. A runner refuses a dirty tree, and
  planning on the cluster would dirty it.
- **Ask the owner before any launch of about 1 GPU-hour or more**, including the estimate (`plan.py --dry` counts × the
  per-job time from X01).
- Primary metric: LPIPS-VGG (D7). Report mean ± SD over n, the paired Wilcoxon test and the win rate (`aggregate.py`).

## 0. One-time setup per machine

| Machine | Where you type | Steps |
|---|---|---|
| **Personal laptop** (RTX 5070 Ti, WSL `censor` env): development, local runs, aggregation | WSL bash | 1. `bash scripts/setup/setup_env.sh` (cu128 nightly spec)<br>2. `export CENSOR_ASSETS=~/censor_assets; bash scripts/setup/fetch_assets.sh --to $CENSOR_ASSETS`<br>3. `bash scripts/setup/fetch_data.sh --root /mnt/d/repos/censor/data`<br>4. before any manual run: `source scripts/setup/env.sh` |
| **CYBERSERVER1**, on hold since 2026-12-15 (Slurm, 1 GPU at a time; no route to the personal laptop) | school laptop PowerShell (VPN) → `ssh` | `docs/CYBERSERVER1_RUNBOOK.md`: `cluster_checks.sh`, then `bootstrap.sh cyberserver1` |
| **alpha, beta, gamma**: AWS g6.2xlarge (1 × L4 each); no scheduler, billed by the hour | personal laptop WSL → `ssh censor-alpha` (`-beta`, `-gamma`) | `docs/AWS_G6_RUNBOOK.md`: launch, then `bootstrap.sh <name>` |

## 0.1 The loop (every experiment)

Personal laptop (WSL):
1. `python scripts/exp/plan.py --exp <XID>` → `experiments/manifests/<XID>.csv`. Read the job count, and the keys it
   shares with other experiments (those run once). Then `git add experiments/manifests/<XID>.csv && git commit && git push`
   (from Git Bash).
2. Local run: `python scripts/exp/run_local.py --exp <XID> --machine laptop [--filter attack=cxgia]`.
3. `python scripts/exp/status.py --exp <XID> --machine laptop` → done / running / failed / pending.
4. `python scripts/exp/collect.py` → `results/registry.csv`.
5. `python scripts/exp/aggregate.py --exp <XID>` → `results/agg/<XID>_*.csv` (mean ± sd, bootstrap CI, paired Wilcoxon,
   win rate; refuses mixed true-gradient hashes / code versions in a cell).

Servers: the same loop, driven by one work list per machine, `experiments/queues/<machine>.queue` (one line per step,
`XID [axis=level,level ...]`, run top to bottom; a job shared by two experiments runs once).
1. Personal laptop: plan, edit the queue file, commit, push. Server: `git pull` (only when nothing runs).
2. Run. AWS and laptop: `run_local.py --queue <machine> --machine <machine>`. Cluster: `make_slurm.py --queue cyberserver1
   --machine cyberserver1 && sbatch slurm/cyberserver1.sbatch`. Both take `--exp <XID> [--filter ...]` in place of
   `--queue`. Running again is always safe: finished jobs are skipped, jobs of a dead worker start again.
3. Watch: `status.py --queue <machine> --machine <machine> --detail`.
4. Results home, any time. AWS and laptop: `bash scripts/exp/sync_back.sh <machine>`. Cluster: `export_results.py` → `scp` →
   `import_results.py` (runbook §5). Then `aggregate.py --exp <XID>`.

## 0.2 Capacity (read before launching anything big)

`captures/prep/scripts/pd_dry.py` plans every def at the **full** budget (13 000 steps × 4 restarts; `calibrated` does
not exist yet). Laptop time per step per restart, CXGIA: ≈ 0.37 s before the lean closure (Phase C smoke), ≈ 0.21 s
with it, **≈ 0.165 s with the speed stack** (`fast_closure`, `clip_cache`, `cublas_workspace_pin: false`;
`docs/reviews/speed_optimizations_PHASE2.md`). Two jobs in parallel on the laptop add 1.25× throughput.

| | jobs | distinct run keys | laptop GPU-h (full budget) |
|---|---|---|---|
| all defs (S0 … X17; X18 and the ResNet halves in the backlog), 0.165 s, 1 job at a time | 2 207 | 1 826 | **≈ 3 400** |
| the same with 2 jobs in parallel | | | **≈ 2 700** |
| of which P3 core (X13, X09, X10, X16, X11), 1 job / 2 jobs | 1 550 | 1 180 | ≈ 2 600 / ≈ 2 100 |
| (the same plan at 0.21 s / at the old 0.37 s) | | | ≈ 4 400 / ≈ 7 600 |

One GPU running all day for the ≈ 30 days left gives ≈ 720 h. **X01 must still cut the cost per job about 4×** (budget
and restarts), and the owner must cut scope after X01. The text plateau stop (`early_stop_gan_txt_plateau: true`)
saves time only in layers of ≥ `early_stop_window` steps. Server packing and MPS (not yet measured) would add capacity
(PHASE2 report §4). Order of the cuts if needed:
1. X17 (d12);
2. X16 at 2 levels per defence;
3. X08 to 3 multipliers;
4. X09 / X10 at N_EVAL / 2.

Every cut is an owner decision, recorded in §5.

**Calibrated budget (2026-12-12, after X01 / X05 / X06).** `captures/prep/scripts/cal_cost.py`: X01 seconds per step per
restart (laptop, 2 jobs in parallel: gifd 0.193, gifd_mmgia 0.245, cxgia 0.222, ig 0.093, ig_mmgia 0.140) × each def's
resolved steps × restarts; keys shared with an earlier def counted once. GPU-h = sum of per-job walls ≈ 2 × wall.

| XID | new keys | laptop GPU-h | XID | new keys | laptop GPU-h |
|---|---|---|---|---|---|
| X05R | 8 | 1 | X16P | 14 | 28 |
| X07 | 120 | 5 | X16 | 540 | 821 |
| X02 | 180 | 357 | X11 | 40 | 57 |
| X13 | 210 | 304 | X08 | 105 | 53 |
| X09 | 180 | 112 | X17 | 90 | 149 |
| X10 | 210 | 417 | **total** | | **≈ 2 300 (≈ 1 150 h wall on one 2-job GPU)** |

**Plan for alpha, beta, gamma (AWS g6.2xlarge) and the laptop (2026-12-15).** One dataset per AWS machine, so every cell
and every paired comparison stays on one machine, and jobs shared by two experiments run once. Job-h = the laptop GPU-h
of the table plus class screening (≈ 6 min per GAN job). Measured (`pack_curve.sh`): an L4 does 9.5 steps/s with 3 jobs
side by side, the laptop 7.2 with 2, so AWS hours = job-h / 2 / 1.32. The laptop runs one job at a time: X16P took
13.2 h for 14 jobs (≈ 55 min each), so laptop hours ≈ job-h / 2.2. pack_curve ran with class screening off (≈ 3 GB a
job); a real GAN job holds ≈ 6.7 GB, so on an L4 3 jobs ≈ 20 of ≈ 22.5 GB: check `nvidia-smi` on the first jobs.

*Phase 1: done 2026-12-18* (X02 180/180, the X13 baselines 240/240 on alpha / beta / gamma; X16P 20/20 on the laptop).
Measured on an L4, 3 jobs side by side, job-h per job (X02 + X13): ig 0.88, ig_mmgia 1.34, gifd 1.64, cxgia 2.02,
gifd_mmgia 2.06; 769 job-h in all, ≈ 256 per machine.

*Between the phases (done 2026-12-18):* the owner kept `clip_schedule: exp_conf` (X02 below) and changed the CXGIA
text side (λ_txt 0.001 + `clip_txt_gate: conf`); defence levels from X16P. All defs replanned; the X13 cxgia cells are
new keys (X02's exp_conf runs no longer share them).

*Phase 2 = all remaining work, on alpha / beta / gamma only (owner 2026-12-18; the laptop runs nothing), 2 jobs at a
time (`jobs_per_gpu: 2`, memory headroom).* Work lists `<machine>_p2`, mandatory experiments first, X14 / X15 last; all
1 471 remaining keys queued, each on one machine. job-h = the measured per-attack job-h above (3 jobs side by side);
guesses: restarts = 1 × 0.35, d12 × 1.8, batch 4 × 3, batch 8 × 6. Hours = job-h / 3 / 0.86 (pack_curve: 2 jobs give
0.86 × the throughput of 3).

| Machine | Work list, in order | jobs | job-h | hours (2 at a time) | at 3 at a time |
|---|---|---|---|---|---|
| alpha | COCO: X13 cxgia 20, X10 80, X09 60, X16 180, X11 unrelated 20, X17 30, X14 b4 20, X15 80 | 490 | ≈ 865 | ≈ 334 (13.9 d) | ≈ 288 (12.0 d) |
| beta | Flickr: the same | 490 | ≈ 865 | ≈ 334 (13.9 d) | ≈ 288 (12.0 d) |
| gamma | CIFAR: X13 cxgia 20, X10 80, X09 60, X16 180; X08 (COCO) 105, X17 30, X14 b8 (both datasets) 16 | 491 | ≈ 845 | ≈ 326 (13.6 d) | ≈ 282 (11.7 d) |

≈ 14 days (± 3; the d12 and batch costs are unmeasured), ≈ $980 for the three at $0.98/h (us-east-1); 2 at a time costs
≈ 2 days more than 3. Plus ≈ 1.5 h on alpha and beta first (training images + stand-in victim for X15). X11's matched
cells are X13 / X10 runs of the same machine. Correct the figures with `status.py` after the first ~10 jobs. First cut if
time gets short: X16 at 2 levels per defence (≈ 1 day less).

## 0.3 Priority / dependency diagram

```
P0  S0 (each machine)                         K1 (closed, Phase A)
     │
P1  R0 (done: ResNet → backlog)  X05 ─┬─► msgi.py select ──► configs/msgi/selected_<model>.yaml
     │                   X05R ─┤        X06 ─┘                 │
     │                          └─► X07 (transfer, msgi.py transfer)
    X01 ──► configs/budget/calibrated.yaml (owner) ────────────┤
     │                                                         ▼
P2  X02 (schedule ablation) ──► owner freezes clip_schedule in cxgia.yaml + ig_cxgia.yaml ──► X04 (analysis of X02 traces)
     │
P3  X13 ─► X09 ─► X10 ─► X16P ─► X16 ─► X11          (budget: calibrated; msgi: selected)
P4  X08   (X18: backlog)
P5  X17; X14 / X15 (built 2026-12-16, run after the mandatory ones); X12 not built (F12 needs an owner go)
```

---

## S0 — Smoke on every machine            Priority: P0   Paper: none   Answers: —
Why: proves env / assets / data / runner / results flow / aggregation end to end on each machine.
Needs: nothing.
Cells: 5 attacks × {COCO, Flickr, CIFAR} × 1 target (id 10), tiny budgets → 15 jobs.
Est. cost: 0.2 GPU-h laptop. Suggested machine: every machine once.
Steps:
  1. python scripts/exp/plan.py --exp S0
  2. (laptop)  python scripts/exp/run_local.py --exp S0 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp S0 --machine cyberserver1 && sbatch slurm/S0_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp S0 --machine <machine>
  4. cluster: export_results.py → scp → import_results.py (§0.1); laptop: python scripts/exp/collect.py
  5. python scripts/exp/aggregate.py --exp S0 && python scripts/exp/tables.py --table VIII --exp S0
Done when: 15/15 DONE on the machine and its rows aggregate (no mixed-hash refusal).
Decision after: none (the cluster half also gives the machine-specific notes for this file).

## R0 — ResNet victim sanity            Priority: P1   Paper: none   Answers: — (backlog item)
Why: GIFD is known to work on ResNet; before ResNet GPU time (X05–X07, X18), check our attacks work on `resnet18_full_d6`.
Needs: nothing.
Cells: {d6, ResNet-d6} × 5 attacks × COCO × 1 proxy id, 2 600 steps, 1 restart → 10 jobs.
Est. cost: ≈ 2.8 GPU-h laptop. Suggested machine: laptop.
Steps:
  1. python scripts/exp/plan.py --exp R0
  2. (laptop)  python scripts/exp/run_local.py --exp R0 --machine laptop
  3. python scripts/exp/status.py --exp R0 --machine laptop
  4. python scripts/exp/collect.py
  5. python scripts/exp/aggregate.py --exp R0   (compare rd6 vs d6 per attack; look at the PNGs in results/runs/laptop/<key>/export/)
Done when: every attack yields a recognisable reconstruction on ResNet-d6, or the failure is diagnosed (ledger row).
Decision after: owner: go / no-go for ResNet in X05–X07 and X18.
**Result (2026-12-11): no-go.** The image attack fails on rd6 (the victim's image gradient carries almost no image
information); the text attack works. Owner: ResNet → backlog. See `docs/reviews/prep_R0_REPORT.md`.

## X01 — Budget and convergence calibration            Priority: P1   Paper: appendix (budgets, runtimes)   Answers: R1-m8
Why: old runs used oversized fixed budgets; X01 sets the budget and restarts for every later run and gives runtimes.
Needs: S0 on the machine used.
Cells: 5 attacks × 3 datasets × 1 proxy id (proposal; the spec's 2 ids = `n: 2`, 30 jobs) at the full budget, true-image
trace every 250 steps → 15 jobs.
Est. cost: ≈ 36 GPU-h laptop, 1 job at a time (≈ 2.4 h per GAN job with the speed stack; was ≈ 80 h), ≈ 29 h with 2
in parallel. **Owner OK needed.** Suggested machine: cyberserver1, or the laptop.
Steps:
  1. python scripts/exp/plan.py --exp X01
  2. (laptop)  python scripts/exp/run_local.py --exp X01 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X01 --machine cyberserver1 && sbatch slurm/X01_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X01 --machine <machine>
  4. export → scp → import (cluster), or collect.py (laptop)
  5. python scripts/exp/convergence.py --exp X01  → results/agg/X01_convergence.{csv,png}, X01_budget.proposed.yaml
Done when: 15/15 DONE; the proposal and the plot exist.
Decision after: **owner writes `configs/budget/calibrated.yaml`** (layout of `full.yaml`; start from the proposal), then
re-runs `plan.py --dry` on the P2–P5 defs for the real GPU-h table and cuts scope (§0.2).
Result (2026-12-12): 15/15 done, 38.7 GPU-h. Proposal: GAN 7 800–9 100 steps × 4 restarts, IG 7 000–8 000 × 1.
**Owner decision (applied):** GAN `dcba.total` 8 000, IG 8 000 / 8 000, 4 restarts for all, `early_stop_window` 500
(`configs/budget/calibrated.yaml`, `configs/attack/phase2_defaults.yaml`). Cost per job vs the full budget: GAN ≈ 0.6×.

## X05 — Image MSGI probes            Priority: P1   Paper: Table V (d6); Table VI (ResNet) in the backlog   Answers: R1-M1
Why: replace the visual-inspection subset choice with an automated proxy-LPIPS rule.
Needs: nothing. (The ResNet half is in the backlog after R0; its lines are commented out in the def.)
Cells: d6 × 4 candidates (`configs/msgi/candidates_fedcola_d6.yaml`) × 3 datasets × 5 proxy ids,
`attack=msgi`, 1 000 / 1 000 steps, 1 restart → 60 jobs.
Est. cost: ≈ 7 GPU-h laptop. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X05
  2. (laptop)  python scripts/exp/run_local.py --exp X05 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X05 --machine cyberserver1 && sbatch slurm/X05_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X05 --machine <machine>
  4. export → scp → import, or collect.py
  5. after X06: python scripts/exp/msgi.py select --model fedcola_d6 --img-exp X05 --txt-exp X06
Done when: `configs/msgi/selected_fedcola_d6.yaml` exists (commit it with the ranking JSON).
Decision after: none by default (the rule picks); the owner may override with a reason in the selection file.
Result (2026-12-12, laptop, 60/60, 2.68 GPU-h): img = **fedcola_img_block_img_emb** (mean LPIPS-VGG 0.801; emb
0.814, def 0.816, block 0.819). Gaps are small, but block+emb is best on every dataset and never beaten per target by
def / block (0 / 15); emb beats it on 6 / 15. Same as the paper default. Ranking: `results/msgi_selection/fedcola_d6.json`.

## X05R — Image MSGI converged reference            Priority: P1   Paper: Table V / VI footnote   Answers: R1-M1
Why: shows the short probe ranks subsets like a converged run (rank correlation).
Needs: nothing.
Cells: X05's d6 candidates × COCO × 2 proxy ids at the paper's MSGI budget (5 000 / 1 000) → 8 jobs.
Est. cost: ≈ 4 GPU-h laptop. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X05R
  2. (laptop)  python scripts/exp/run_local.py --exp X05R --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X05R --machine cyberserver1 && sbatch slurm/X05R_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X05R --machine <machine>
  4. export → scp → import, or collect.py
  5. read by msgi.py transfer (X07)
Done when: 8/8 DONE.
Decision after: none.
Result (2026-12-12, laptop, 8/8, 1.11 GPU-h): converged (5 000 / 1 000) COCO LPIPS-VGG block+emb 0.746, def 0.753,
emb 0.784, block 0.784 (n = 2 each). Spearman probe vs converged 0.8 (def and emb swap); same winner.

## X06 — Text MSGI            Priority: P1   Paper: Table VII   Answers: R1-M1
Why: which text gradients recover the caption fastest.
Needs: nothing. (The ResNet half is in the backlog.)
Cells: 4 text candidates × d6 × {COCO, Flickr} × 5 proxy ids, probes as X05 → 40 jobs (10 shared with X05).
Est. cost: ≈ 4 GPU-h laptop. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X06
  2. (laptop)  python scripts/exp/run_local.py --exp X06 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X06 --machine cyberserver1 && sbatch slurm/X06_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X06 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/msgi.py select … (see X05 step 5)
Done when: 40/40 DONE and the selection is written.
Decision after: as X05.
Result (2026-12-12, laptop, 40/40, 1.84 GPU-h; 10 keys shared with X05): txt = **fedcola_txt_block_txt_emb** (mean steps
to a perfect caption 152; block 153, def 201, emb never: BLEU 0). Every other subset recovers all 10 captions.

## X07 — MSGI transfer            Priority: P1   Paper: new Table "Automated MSGI"   Answers: R1-M1
Why: does the proxy choice hold on held-out evaluation targets?
Needs: X05, X05R.
Cells: d6 × 4 image candidates × 3 datasets × 10 eval ids, probe budget → 120 jobs.
Est. cost: ≈ 13 GPU-h laptop. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X07
  2. (laptop)  python scripts/exp/run_local.py --exp X07 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X07 --machine cyberserver1 && sbatch slurm/X07_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X07 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/msgi.py transfer --model fedcola_d6   → results/msgi_selection/fedcola_d6_transfer.json
Done when: the transfer JSON exists (Spearman proxy vs eval, probe vs converged; selected vs paper default vs oracle).
Decision after: none.
Result (2026-12-12, laptop, 120/120, 5.25 GPU-h): the proxy choice transfers. Eval mean LPIPS-VGG pooled over 3 datasets
× 10 eval ids: block+emb 0.829, emb 0.832, def 0.839, block 0.844 → Spearman proxy vs eval 1.0; selected = paper
default = eval oracle (block+emb). Paired vs def: block+emb lower on every dataset (diff 0.009–0.010, Wilcoxon
p 0.002–0.037; def wins 0–30 %). JSON: `results/msgi_selection/fedcola_d6_transfer.json`.

## X02 — CWSF schedule ablation            Priority: P2   Paper: Table XVI (extended)   Answers: R1-M3
Why: is confidence scheduling better than simpler schedules (and the warm-up idea)? Picks the final CXGIA.
Needs: X01 (`calibrated.yaml`), X05 / X06 (selection).
Cells: {none = GIFD, constant, cosine_t, exp_conf, warmup_conf, GIFD+MMGIA} × 3 datasets × 10 eval ids → 180 jobs.
Est. cost: ≤ 960 GPU-h laptop at the full budget; the real figure comes from X01. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X02
  2. (laptop)  python scripts/exp/run_local.py --exp X02 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X02 --machine cyberserver1 && sbatch slurm/X02_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X02 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X02
Done when: 180/180 DONE; every schedule compared with exp_conf.
Decision after: **owner freezes `clip_schedule`** in `configs/attack/cxgia.yaml` and `ig_cxgia.yaml` (re-plan the later defs).
**Done 2026-12-18 (180/180).** LPIPS-VGG mean over COCO / Flickr / CIFAR: warmup_conf 0.542, exp_conf 0.543, none (GIFD)
0.543, cosine_t 0.547, constant 0.554, GIFD+MMGIA 0.554. No paired LPIPS-VGG comparison reaches p < 0.05 (closest:
exp_conf vs none on COCO, −0.015, p 0.064, 8 / 10 wins); gaps ≤ 0.03 against a target spread of 0.04–0.13. Text: every
CLIP schedule ends worse than GIFD (ROUGE-1 0.59–0.76 vs 0.82; caption exact at the end 0–3 % vs 20 %, though exact at
some step in up to 23 %: the drift of B41). Tables `results/agg/X02_cells.csv`, `X02_compare.csv`.
**Owner decision 2026-12-18:** `clip_schedule: exp_conf` stays (LPIPS best with warmup_conf; the choice is discussed in
the paper ablation); the CXGIA text side changes (text λ 0.001, `clip_txt_gate: conf`, B37), so X02's CLIP cells now
name `attack=cwsf` (the pre-change form, same keys) and the final `cxgia` differs from X02's exp_conf cell only there.

## X04 — Generic-pull diagnostic            Priority: P2   Paper: new Fig (trajectories)   Answers: R1-M3
Why: show CLIP sim rising while LPIPS worsens late, without decay. Analysis only (0 GPU).
Needs: X02.
Cells: X02 traces (`export/trace.jsonl.gz`: λ, sim_cross, clip_sim_true_img, lpips_vgg per step).
Est. cost: 0 GPU. Suggested machine: laptop.
Steps:
  1. –
  2. –
  3. –
  4. X02 results imported
  5. trajectory figure script: written when the X02 traces exist (scripts/exp/figures.py, B8)
Done when: the figure is in the paper draft.
Decision after: none.

## X13 — Main comparison            Priority: P3   Paper: Table VIII + Fig 1   Answers: R2-W2, R1-M6, R1-M5
Why: the paper's main claim, with n = 20, statistics and win rate.
Needs: X01, X02 (frozen schedule), X05 / X06.
Cells: 5 methods × 3 datasets × 20 eval ids → 300 jobs (60 shared with X02: gifd, gifd_mmgia; the cxgia cells are new
keys since the 2026-12-18 text-side change).
Est. cost: ≤ 1 120 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X13
  2. (laptop)  python scripts/exp/run_local.py --exp X13 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X13 --machine cyberserver1 && sbatch slurm/X13_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X13 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X13 && python scripts/exp/tables.py --table VIII --exp X13
Done when: 300/300 DONE; Table VIII regenerated.
Decision after: optional seeds {1, 2} for X13 only (owner, if budget allows).

## X09 — Leakage-channel factorial            Priority: P3   Paper: Table VIII extended / Δ table   Answers: R1-M2, R2-W1
Why: operational intrinsic / extrinsic channels; Δ_CLIP as an extra channel.
Needs: X13 (the cells it extends).
Cells: {IG + CLIP + final schedule (`ig_cxgia`), GAN prior-only, GAN + CLIP prior-only} × 3 × 20 → 180 jobs. Prior-only
cells: matching weight 0, constant λ, 1 restart (Phase C report §3).
Est. cost: ≤ 480 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X09
  2. (laptop)  python scripts/exp/run_local.py --exp X09 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X09 --machine cyberserver1 && sbatch slurm/X09_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X09 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X09   (plus X13 rows for the full factorial)
Done when: 180/180 DONE.
Decision after: none.

## X10 — Leave-one-out            Priority: P3   Paper: new Table "Ablation"   Answers: R1-M5, R1-M7
Why: which component matters.
Needs: X13.
Cells: CXGIA, −CLIP (= GIFD), −MSGI (def subsets), −CWSF (constant λ), −TV, −patch × 3 × 20 → 360 jobs (150 shared).
Est. cost: ≤ 1 120 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X10
  2. (laptop)  python scripts/exp/run_local.py --exp X10 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X10 --machine cyberserver1 && sbatch slurm/X10_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X10 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X10
Done when: 360/360 DONE.
Decision after: none.

## X16P — Defence grid pilot            Priority: P3   Paper: none   Answers: R2-W3
Why: confirm the strength grid spans "no effect → attack broken" before X16.
Needs: X01; `configs/defence/dp_clip.yaml` (d6 calibrated 2026-12-10).
Cells: CXGIA × {none, dp z 1e-5 / 1e-4 / 1e-3 / 1e-2 / 1e-1, top-k 10 / 1 / 0.1 / 0.01 %} × COCO × 2 proxy ids → 20 jobs.
Result 2026-12-15 (first 14): LPIPS none 0.486, dp 1e-5/1e-4/1e-3 0.510/0.511/0.553, top-k 10/1/0.1 % 0.509/0.569/0.648
(IG without a prior ≈ 0.80 on COCO), far from broken, so the owner added dp 1e-2 / 1e-1 and top-k 0.01 % (6 jobs).
Those: dp 1e-2 / 1e-1 0.739 / 0.783 (≈ broken), top-k 0.01 % 0.722 (close). 20/20 done, 18.8 job-h, 0 failed.
Est. cost: ≈ 70 GPU-h laptop at the full budget (much less once calibrated). Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X16P
  2. (laptop)  python scripts/exp/run_local.py --exp X16P --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X16P --machine cyberserver1 && sbatch slurm/X16P_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X16P --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X16P
Done when: LPIPS rises across each defence's levels from ≈ none to ≈ broken.
Decision after: owner fixes the 3 levels per defence in X16.yaml (done 2026-12-15: dp 1e-3 / 1e-2 / 1e-1, top-k 1 / 0.1 / 0.01 %).

## X16 — Defence analysis            Priority: P3   Paper: new Table + Fig "LPIPS vs strength"   Answers: R2-W3, R2-W2
Why: robustness to simple defences (non-adaptive attacker; CENSOR in the backlog).
Needs: X16P, X13.
Cells: {IG, GIFD, CXGIA} × {none, DP z 1e-3 / 1e-2 / 1e-1, top-k 1 / 0.1 / 0.01 %} × 3 × 10 → 630 jobs (90 shared).
Levels: owner 2026-12-15 from X16P (small effect → clear → ≈ broken).
Est. cost: ≤ 2 900 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X16
  2. (laptop)  python scripts/exp/run_local.py --exp X16 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X16 --machine cyberserver1 && sbatch slurm/X16_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X16 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X16
Done when: 630/630 DONE.
Decision after: none.

## X11 — Unrelated-pair study            Priority: P3   Paper: Sec V-B (small table)   Answers: R1-M2
Why: keeps R2's praised finding, now with numbers (caption from id + 5).
Needs: X13.
Cells: {IG, CXGIA} × {matched, unrelated k = 5} × {COCO, Flickr} × 10 → 80 jobs (40 shared).
Est. cost: ≤ 210 GPU-h laptop at the full budget. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X11
  2. (laptop)  python scripts/exp/run_local.py --exp X11 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X11 --machine cyberserver1 && sbatch slurm/X11_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X11 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X11
Done when: 80/80 DONE; `caption_id` = id + 5 in the unrelated rows.
Decision after: none.

## X08 — Sensitivity sweep            Priority: P4   Paper: Fig "sensitivity" + hyperparameter table   Answers: R1-M7, R1-m7
Why: weight sensitivity and selection guidance.
Needs: X02 (frozen schedule; θ_on levels only if `warmup_conf` wins).
Cells: CXGIA × {λ_cross, λ_patch, λ_tv, α, τ} × {0.1, 0.3, 3, 10} + base × COCO × 5 eval ids, calibrated budget with 1 restart → 105 jobs.
Est. cost: ≤ 140 GPU-h laptop at the full budget. Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X08
  2. (laptop)  python scripts/exp/run_local.py --exp X08 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X08 --machine cyberserver1 && sbatch slurm/X08_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X08 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X08   (figure: scripts/exp/figures.py, when the data exists)
Done when: 105/105 DONE.
Decision after: none.

## X18 — Architecture robustness (ResNet victim)            Priority: BACKLOG   Paper: Table "ResNet victim"   Answers: R1-M1, R1-M3
**Backlog (owner 2026-12-11): R0 no-go (`docs/reviews/prep_R0_REPORT.md`). Do not plan or run.**
Why: the final method and the ranking hold on a differently organised victim.
Needs: R0 (go), X05 / X06 (ResNet selection), X02.
Cells: 5 methods × 3 datasets × 10 eval ids on `resnet18_full_d6` (patch prior off, B52) → 150 jobs.
Est. cost: ≤ 800 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X18
  2. (laptop)  python scripts/exp/run_local.py --exp X18 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X18 --machine cyberserver1 && sbatch slurm/X18_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X18 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X18
Done when: 150/150 DONE.
Decision after: none.

## X17 — Depth (d12)            Priority: P5   Paper: Tables IX–XI   Answers: —
Why: keeps "depth as implicit defence", if time allows; otherwise a written limitation.
Needs: X02.
Cells: {GIFD, IG+MMGIA, CXGIA} × 3 × 10 on `fedcola_d12`, paper subsets → 90 jobs.
Est. cost: ≤ 480 GPU-h laptop at the full budget. **Owner OK needed.** Suggested machine: cyberserver1.
Steps:
  1. python scripts/exp/plan.py --exp X17
  2. (laptop)  python scripts/exp/run_local.py --exp X17 --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp X17 --machine cyberserver1 && sbatch slurm/X17_cyberserver1.sbatch
  3. python scripts/exp/status.py --exp X17 --machine <machine>
  4. export → scp → import, or collect.py
  5. python scripts/exp/aggregate.py --exp X17
Done when: 90/90 DONE, or dropped by the owner (§0.2).
Decision after: keep or remove Tables IX–XI.

## X14 — Batch size            Priority: P5 (after the mandatory runs)   Paper: new Table "Batch size"   Answers: R1-M6, R1-M4
Why: does the attack (and CXGIA's margin) survive a client gradient of B pairs (R1-M4's aggregation proxy)?
Needs: F10 (built 2026-12-16), the X02 decision (cxgia keys: replan X14 after it), X13 for the B = 1 reference.
Cells: {IG, IG+MMGIA, GIFD, CXGIA} × B {4, 8} × {COCO, Flickr}; batches of consecutive eval ids: 5 × 4 (all 20 ids),
2 × 8 (ids 10..160) → 56 jobs. B = 1 = the X13 cells on the same ids.
How a batch runs: per-pair CLIP terms (pair j = image j + caption j), one BigGAN class row per image (screening scores
each class with the whole batch generated from it), then the B reconstructed pairs are matched to the ground truth by
image LPIPS (Hungarian; the caption travels with its image). The victim loss stays the paper's per-pair cosine,
mean-reduced over the batch. Metrics = the batch mean; per image in result.json `batch.per_image`.
Est. cost: unmeasured until the first jobs (a B = 8 job ≈ 2–4× a B = 1 job). ≈ 150–250 job-h.
Steps: replan (`plan.py --exp X14`) after the X02 decision; queues `alpha_p3` / `beta_p3` (B = 4) and `gamma_p3` (B = 8),
runbook §8; `aggregate.py --exp X14`.
Done when: 56/56 DONE.
Decision after: table layout (B = 1 / 4 / 8 per attack and dataset).

## X15 — Trained victims            Priority: P5 (after the mandatory runs)   Paper: new Table "Trained victims"   Answers: R1-M6
Why: the paper attacks an untrained victim; R1-M6 asks for partially and fully trained models.
Needs: F11 (built 2026-12-16), training images on the machine (`scripts/fetch_train_data.py`), the X02 decision (replan).
Victim: `scripts/train/train_victim.py` trains the attack's own untrained victim centrally on FedCola's train split
(COCO: first 50 000 caption ids ≈ 10 000 images; Flickr30k: train.csv, 50 000 captions of 10 000 images) with a
symmetric InfoNCE loss (owner: contrastive — the per-pair cosine loss has a collapsed minimum). `partial` = 1 epoch,
`converged` = lowest validation loss when it stops improving (patience 2). The attacked client keeps batch 1 and the
per-pair cosine loss. MSGI subsets and budgets stay those tuned on the untrained victim (state this in the paper).
Cells: {IG, IG+MMGIA, GIFD, CXGIA} × {partial, converged} × {COCO, Flickr} × 10 eval ids → 160 jobs. Untrained = X13.
Est. cost: ≈ 220 job-h (as X13 per job) + ≈ 1 h training per dataset.
Steps: runbook §8 (fetch training images, train, run `alpha_p3` / `beta_p3`); `aggregate.py --exp X15`.
Done when: 160/160 DONE; each cell's victim sha256 is one value (result.json `victim`).
Decision after: table layout.

## X12 — Unimodal clients            Priority: P5
Not built: F12 needs an owner go (`docs/prep_experiments.md` Phase C). Until then it is a written limitation.

---

## 4. Before reporting anything

- GIFD-type rows: the final layer's best-so-far row (`Best_first_12_layer_*`); GAN-free rows: `joint`. `result.json`
  holds that row; mean ± SD with n; paired Wilcoxon and win rate from `aggregate.py`.
- Same targets, victim (true-gradient hash per target, V4) and code version in every compared cell (`aggregate.py`
  refuses mixtures); GPU types may mix (owner 2026-12-10), and are recorded.
- Shared components across compared methods: subsets, budgets, restarts, seeds, TV / patch weights, CLIP mode and λ (T9).
- The ledger's open high-severity items (ROADMAP.md) are checked first.
- Every number traces to a run key → `results/runs/<machine>/<key>/export/result.json` (commit, machine, GPU, config).

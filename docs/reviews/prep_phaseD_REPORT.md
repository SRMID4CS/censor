# prep_experiments — Phase D report (EXPERIMENTS.md runbook)

**Status:** written 2026-12-10, not committed (waiting for owner review). Built on the laptop only; the cluster half of
S0 is still pending (Phase B §3).

## 1. What was built

| item | where | notes |
|---|---|---|
| Runbook | `EXPERIMENTS.md` | §0 setup per machine, §0.1 the loop (laptop + cluster via school-laptop PowerShell), §0.2 capacity, §0.3 dependency diagram, then one section per experiment in the spec template. The old plan moved to `docs/EXPERIMENTS_v1.md` (keeps the §3.0 λ record); 6 files repointed |
| Experiment defs | `experiments/defs/{R0, X01, X05, X05R, X06, X07, X02, X13, X09, X10, X16P, X16, X11, X08, X18, X17}.yaml` (+ S0) | Every §5 experiment. X04 is analysis only. X14 / X15 / X12 are not built (F10–F12). |
| Named target sets | `configs/eval_targets.yaml` (10 … 200, N_EVAL 20), `configs/proxy_targets.yaml` | Defs write `targets: eval`, `{use: eval, n: 10}` or `proxy`. |
| Budget presets | `configs/budget/full.yaml`; `calibrated.yaml` after X01 | A def's `budget: <name>` appends the overrides for its attack. A cell's own value wins. A def needing `calibrated` refuses to plan until it exists. |
| MSGI hook | `msgi: selected` → `+msgi=selected_<model>` | Refused until X05 / X06 + `msgi.py select`. A cell that sets both subsets itself (X10 −MSGI) gets no hook. |
| New attack preset | `configs/attack/ig_cxgia.yaml` | IG + CLIP + CWSF, for the X09 "IG + CLIP with the final schedule" cell. |
| X01 analysis | `scripts/exp/convergence.py` | Per job and restart: final LPIPS, the step within δ of the best (t_conv), s/step, and the best-of-restarts gain. Output: plot + `X01_budget.proposed.yaml` (the owner writes `calibrated.yaml`). |
| X07 analysis | `msgi.py transfer` | Spearman proxy vs eval and probe vs converged; selected vs paper default vs oracle. |
| Tests | `tests/exp/test_phase_d.py` | 22 tests, including "every def composes and validates" (one target per cell). Suite: **502 passed, 16 skipped**. |
| Manifests | S0, R0, X01, X05, X05R, X06, X07 | Planned. The rest need `calibrated.yaml` first. |

**One config change.** `trace_eval_every` is now 250 in every paper preset (it was 0). The Phase C smoke measured no
wall cost. With one setting everywhere, cells that appear in several experiments (X02 / X13 / X10 / X16 / X11) keep a
single run key and run once. It also gives every paper run an LPIPS trajectory (X04, loss-magnitude figure). Golden
is unaffected (DEFAULT 0).

## 2. Capacity: the main finding

Dry plan of every def at the full budget (`captures/prep/scripts/pd_dry.py`; laptop 0.37 s per step per restart):

| XID | jobs | new keys | laptop GPU-h | | XID | jobs | new keys | laptop GPU-h |
|---|---|---|---|---|---|---|---|---|
| S0 | 15 | 15 | 0.2 | | X13 | 300 | 210 | 1 124 |
| R0 | 10 | 10 | 2.8 | | X09 | 180 | 180 | 483 |
| X01 | 15 | 15 | 80 | | X10 | 360 | 210 | 1 124 |
| X05 | 135 | 135 | 15 | | X16P | 14 | 13 | 70 |
| X05R | 18 | 18 | 9 | | X16 | 630 | 540 | 2 891 |
| X06 | 80 | 70 | 8 | | X11 | 80 | 40 | 214 |
| X07 | 120 | 120 | 13 | | X08 | 105 | 105 | 141 |
| X02 | 180 | 180 | 964 | | X18 | 150 | 150 | 803 |
| | | | | | X17 | 90 | 90 | 482 |

**Total: 2 101 distinct jobs, ≈ 8 400 laptop GPU-hours.** One GPU running all day until the deadline gives ≈ 720 h. X01
has to cut the cost per job by about 10× (budget and restarts; R5 in `docs/EXPERIMENTS_v1.md` §2.1). After that the
owner cuts scope; `EXPERIMENTS.md` §0.2 lists the order.

## 3. For the owner

1. **Review, then commit.** After the commit, finish S0 on the laptop: 6 of 15 jobs ran under the Phase C code before
   the tree went dirty. The trace default changed, so S0 re-planned to new keys and all 15 run again.
2. **X01 size:** 1 proxy target per dataset (15 jobs, ≈ 80 laptop GPU-h; my proposal) or the spec's 2 (30 jobs,
   ≈ 160 h)? The 4 restarts per job already give 4 trajectories per cell.
3. **Launch approval** (≥ 1 GPU-h each): R0 (≈ 3 h, laptop; the ResNet sanity check) and X01 (laptop now, or
   CYBERSERVER1 once access works).

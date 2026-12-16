# Feature: prep_experiments

**Type:** Implementation, phased. Each phase ends with a short report and an owner go/no-go before the next phase starts.
**Owner:** Lakith. **Written:** 2026-12-10. **Deadline context:** TDSC revision due 9 Jan 2027 (extension requested/pending).
**Inputs:** `docs/reviews/review_implementations_REPORT.md` (+ 3 CSVs), `ROADMAP.md`, `EXPERIMENTS.md`, `docs/main.tex`.
**Outputs:**
1. A repo that runs every planned experiment on any of our machines with a few commands, and brings results back with one command.
2. A rewritten `EXPERIMENTS.md`: a step-by-step runbook, one section per experiment, followed line by line.
3. Paper-ready tables, generated in the existing paper table layouts.

---

## 0. Decisions already made (do not re-open; flag only if something blocks)

| # | Decision |
|---|---|
| D1 | **Primary victim: FedCola-d6 for every experiment.** Second architecture: a **ResNet image-path victim**, used for (a) MSGI transfer (R1-M1) and (b) an architecture-robustness check of the final method. Default: `resnet18_full` (most different layer organisation); fall back to `mome_resnet18_small` if `resnet18_full` cannot run the multimodal attacks — report which. **d12 is secondary** (depth tables only, last priority). No d2/d4. |
| D2 | **DCBA is dropped entirely.** Uniform `[1000]*13` (= GIFD) is the only GAN schedule. `cxgia` = GIFD + CLIP + CWSF. Remove the DCBA knobs from configs and presets. Keep `src/config/dcba.py` + T1 only while legacy floors need them. Paper Tables XII–XV and Figs 5–6 go away. |
| D3 | **One CLIP λ / one schedule config for all datasets** (B47: no per-dataset tuning). Same value for baselines and proposed. |
| D4 | IG budget = GIFD budget (whatever X01 sets). CIFAR target ids = 10, 20, …; same id rule on all datasets. Unrelated-pair offset k = 5. |
| D5 | "Untrained" = the paper's setting (`--pretrained`: ImageNet ViT-S image path + shared norm, random text path). The paper text will say so (B13/B43). A fully random victim is an optional extra column only. |
| D6 | **Simple defence analysis:** (a) DP-style clip + calibrated Gaussian noise on the shared gradient; (b) top-k gradient sparsification (pruning). 3 strengths each. Non-adaptive attacker (the attacker does not model the defence). CENSOR only if it can be adapted cheaply in a new module (D4 rule: do not edit `defense.py`). No utility measurement. |
| D7 | LPIPS (VGG) is the **primary metric**, declared before results. PSNR/SSIM/LPIPS-Alex are secondary and still reported. |
| D8 | CLIP mode `full` (B01 fixed), per-side λ as decided in B37, **pending K1**. Seed 0 victim (B32), deterministic on (B33). |
| D9 | Keep the paper's structure and table layouts wherever possible (§6 table map) to minimise the rewrite. |
| D10 | Hardware: laptop (RTX 5070 Ti, sm_120), RMIT Slurm clusters (SCT: A100 ×7; SEG: A100 ×4; Cyber: A40 ×2, RTX 4090 ×2), RMIT AI servers without Slurm (A5000, 2080 Ti, 1080 Ti; bookable), AWS g6 (L4) and g4dn (T4). |

## 1. Rules

- Follow `CLAUDE.md`. Two-phase discipline: within each phase below, report the plan for anything not fully specified here before writing code.
- **Golden safety net:** every change must keep `golden/` verification identical with `LEGACY_PINS`, unless the change is a deliberate fix. Deliberate fixes get a new ledger row and a re-baseline note.
- **One source of truth** for each value: budgets, λ, subsets, targets and seeds live in config. Scripts must not hard-code them.
- Every run must be **reproducible from its run record alone**: commit, resolved config, machine, GPU and seed.
- Prefer small, boring tooling (bash + Python stdlib + pandas), not new frameworks.
- At the end of each phase: run tests and golden, then update `ROADMAP.md` (status, ledger rows, new commands).

---

## Phase A: Verification (before anything is run for the paper)

Report each item as **pass / fixed (ledger id) / owner decision**. Use short probes; outputs go to `captures/prep/`.

| id | verify | how | pass criterion |
|---|---|---|---|
| V1 | **Patch consistency regulariser** works as intended | (1) Compare the implementation with the GradViT definition (Hatamizadeh et al., CVPR 2022). (2) Patch size must come from the victim (`resolve_patch_size`), not the name. (3) Gradient of the term w.r.t. the image/latent must be non-zero, with a sensible magnitude vs the matching loss (log both). (4) On/off probe on 2 targets: report LPIPS and a visual. (5) On ResNet victims (no patches, B08) the term must be **refused or disabled automatically**, with a log line. | definition matches (or the deviation is documented); non-zero gradient; ResNet handled |
| V2 | TV and `image_norm` | as V1 (3); confirm `image_norm: 0` everywhere | documented |
| V3 | **K1**: CLIP `full` mode does what the paper describes | run K1. Report CLIP sim(recon image, **true image**) and sim(recon image, true caption) vs step, for IG+MMGIA and CXGIA, 2 targets | owner reviews; if co-adaptation shows, fall back to `image` mode (D8) |
| V4 | Same victim weights, targets and seed across all methods of a cell | assert in code (true-gradient hash written to the run record; aggregation refuses mixed hashes within a cell) | hash equal across methods |
| V5 | Metrics in pixel space; LPIPS inputs in [−1, 1] | unit test on a known pair | pass |
| V6 | B46 side rule | fix: CLIP side taken from the closure's modality, not the subset string | test with `def` and list subsets |
| V7 | ResNet victim runs every attack in the plan (IG, IG+MMGIA, GIFD, GIFD+MMGIA, CXGIA, MSGI probes) | 1 target, short budget, each attack | runs, or a list of blockers |
| V8 | Cross-GPU numerical drift | the same cell (CXGIA, 1 target, short budget) on 2 GPU types (laptop + one RMIT/AWS) | report the LPIPS difference; sets the hardware rule in §4.6 |

**Ask the owner** at the end of Phase A: V1 result, V3/K1 result, V7 blockers, V8 drift.

---

## Phase B: Run infrastructure ("run anything anywhere")

### B1. Environments
- `env/` with **two** pinned conda specs and one installer:
  - `env/censor-cu12.yml`: stable PyTorch + CUDA 12.x. For sm_61–sm_90: A100, A40, A5000, 4090, 2080 Ti, 1080 Ti (verify that sm_61 is still supported; if not, mark the 1080 Ti machine unsupported), L4, T4.
  - `env/censor-cu128-nightly.yml`: the laptop (sm_120), matching today's working env.
- `scripts/setup/setup_env.sh`: reads the GPU's compute capability (`nvidia-smi --query-gpu=compute_cap`), picks the spec, creates or updates the env, and runs a 30 s self-test (import, one forward/backward on d6, LPIPS, CLIP, BigGAN load).
- Every package version is pinned. Record `pip freeze` in the run record (hash only, plus the file under `env/lock/`).

### B2. Assets and data (compute nodes may have no internet)
- `scripts/setup/fetch_assets.sh --to $CENSOR_ASSETS`: pre-download every model weight the attacks need into one folder. That covers BigGAN-deep-256, CLIP ViT-B/32, LPIPS VGG/Alex, the BERT tokenizer, the ViT-S ImageNet weights, and the ResNet weights. Set `HF_HOME`, `TORCH_HOME` and similar so runs read from that folder only, **offline**.
- `scripts/setup/fetch_data.sh`: instructions and checks for CIFAR-100, COCO (val2014 + captions + id files) and Flickr30k under `$CENSOR_DATA_ROOT`. It verifies file counts and checksums. Fix B49 (no literal `N/A/` root).
- `scripts/setup/pack_bundle.sh` / `unpack_bundle.sh`: one tarball of assets + data subset (only the attacked target ids + whatever the victim init needs), for copying to machines with small quotas (Cyber 100 GB, AI 150 GB).

### B3. Machine profiles
- `configs/paths/<machine>.yaml` + `machines.yaml` (one entry per machine) holding:
  - name, scheduler (`slurm` / `none`), partition, QoS, GPU type, GPUs, max wall, concurrent jobs per GPU (default 2 on ≥ 24 GB, 1 below), env name;
  - `CENSOR_DATA_ROOT`, `CENSOR_OUTPUT_ROOT`, `CENSOR_ASSETS`;
  - ssh host alias and the rsync path for sync-back.
- Machines: `laptop`, `rmit_sct` (A100, QoS `low_gpu`: 1 GPU, 2 jobs, 2 days), `rmit_seg` (A100, `low_gpu` 10 jobs / `job_array` 32 jobs, 24 h), `rmit_cyber` (A40/4090, `job_array` 20 jobs, 24 h; `lng_job` 48 h), `rmit_ai_<host>` (no Slurm), `aws_g6` (L4), `aws_g4` (T4). Values come from `docs/` (the RMIT page facts); mark anything uncertain `OWNER`.
- Fix B51: victims selectable by preset (`model=fedcola_d6|resnet18_full|fedcola_d12`).

### B4. Experiment definitions → job manifest
- `experiments/defs/<XID>.yaml`: one file per experiment (§5). Each holds: axes (attack, dataset, victim, defence, strength, subset, schedule, weight multiplier…), fixed overrides, targets (`n`, id rule), seeds, budget reference (`budget: calibrated` → `configs/attack/budget/calibrated.yaml`), priority, paper table id.
- `scripts/exp/plan.py --exp XID`: expands the definition into `experiments/manifests/XID.csv`, **one row per job = one (cell, target, seed)**.
  - Each row carries a **run key**: a hash of the fully resolved config + target + seed + commit-independent code version tag.
  - **Identical cells across experiments share a run key and run once.** Examples: X13 CXGIA = X09 cell; X10's "−CLIP" = GIFD. Later experiments reuse the result.
- Per-target jobs keep every job well under the 24 h wall. Measure in X01 and warn if any job is estimated above 80 % of the machine's wall limit.

### B5. Runners
- `scripts/exp/run_local.py --exp XID --machine M [--parallel 2] [--filter key=val] [--limit N]`: runs pending jobs from the manifest on one machine, skipping finished ones. It survives restarts.
- `scripts/exp/make_slurm.py --exp XID --machine M [--filter …]` → `slurm/XID_M.sbatch`, a job array over pending manifest rows, with the QoS, partition, wall and `--gres` from the machine profile. Optionally it packs 2 jobs per GPU (one array task = 2 rows run concurrently). The owner then runs `sbatch slurm/XID_M.sbatch`.
- **Claiming / no double work:** a job writes `RUNNING` (host, start time) into its run dir, and `DONE` / `FAILED` at the end. Runners skip `DONE`, and skip `RUNNING` younger than the wall limit. Different machines get disjoint shards (`--shard i/N` or `--filter`), so no shared lock is needed.
- `scripts/exp/run_one.py --key <run key>`: re-runs one job (for failures).

### B6. Run record → registry
Each job writes, besides the existing files, `result.json` (small, < 10 kB) containing:
- run key, exp ids that use it, commit + dirty flag, machine, GPU name, env lock hash;
- resolved config essentials: arch, dataset, attack, schedule, defence + strength, subset, B, model state, seed, target id;
- **true-gradient hash** (V4);
- metrics of the selected row (`Best_first_*`): LPIPS-VGG, LPIPS-Alex, PSNR, SSIM, text exact / F1, iterations to length / perfect;
- stop iteration(s), wall-clock, peak memory;
- paths to the best reconstruction PNG and the per-step trace.

Supporting scripts:
- `scripts/exp/collect.py` → `results/registry.csv` (one row per job; columns as in the review §9 run-log sheet). It is the Excel-friendly file.
- `scripts/exp/status.py [--exp XID]` → per experiment: done / running / failed / pending counts, plus GPU-hours used and remaining (estimated from X01).

### B7. Sync back
- `scripts/exp/sync_back.sh <machine> [--exp XID]`: rsync over ssh **only small files** (`result.json`, `table_*.csv`, best PNGs, traces ≤ a few MB, run records) into `results/runs/<machine>/…`, then run `collect.py`. Heavy files stay remote.
- `scripts/exp/sync_code.sh <machine>`: push the current commit to a machine (git fetch + checkout of a tag). Runs refuse a dirty tree unless `--allow-dirty`.
- AWS: the same over ssh, plus an option to stop the instance after the queue drains.

### B8. Aggregation → paper tables
- `scripts/exp/aggregate.py --exp XID` reads `registry.csv` and produces:
  - per-cell mean ± sd and 95 % CI (bootstrap);
  - **paired** Wilcoxon signed-rank test vs a named reference (e.g. CXGIA vs GIFD) on matched targets, plus the per-target win rate.
  - It refuses to mix true-gradient hashes or code versions within a cell, and warns on mixed GPU types (§4.6).
- `scripts/exp/tables.py --table <paper table id>` → LaTeX in the **existing paper layouts** (§6), written to `paper_tables/`. Bold for best, a dagger for significant. Also writes a CSV.
- `scripts/exp/figures.py`: the trajectory and sensitivity figures (§5).

**Phase B done when:** a smoke experiment `S0` runs, syncs and aggregates on the laptop **and** on one RMIT Slurm machine (S0 = 1 target × each attack × short budget × d6).

---

## Phase C: Method and analysis features

| id | feature | for | notes |
|---|---|---|---|
| F1 | **Per-step logging hook** (B50): per term raw + weighted loss, λ_cross(t), w_m, C_m, CLIP sim (img–txt, img–true-img offline), wall-clock; every N steps (default 50), to `trace.jsonl` | R1-M7, R1-M3, X04 | off by default in golden presets |
| F2 | **CWSF schedule enum** `clip_schedule`: `none`, `constant`, `cosine_t` (time-based), `exp_conf` (current), `warmup_conf` (low λ until C_min ≥ θ_on, then λ_max, then exp decay in confidence), plus the MMGIA quality term as its own preset. Pass the step index and total budget into the closure. | R1-M3 | unit test plotting λ(t) per schedule |
| F3 | **Prior-only switch**: weight on the image gradient-matching term (0 = off), with GAN + TV + patch + CLIP kept; text unchanged | R1-M2, R2-W1 | test: zero matching gradient |
| F4 | **Leave-one-out toggles** reachable as flat keys: MSGI (subset → `def`), CLIP, CWSF (→ constant λ), TV, patch | R1-M5, R1-M7 | mostly exists; verify |
| F5 | **Weight multipliers** for the sensitivity sweep: `λ_cross`, `λ_patch`, `λ_tv`, `α`, `τ` (+ `θ_on` if `warmup_conf` wins) | R1-M7, m7 | as multipliers on the base value |
| F6 | **Automated MSGI**: enumerate candidate subsets per modality from the victim (embedding / blocks / all-modality / total + per-block groups if cheap); short probes (K steps, 1 restart) on **proxy targets** (ids disjoint from the evaluation ids); rank by proxy LPIPS (image) or iterations-to-perfect (text); write `msgi_selection.json` per victim, which later experiments read | R1-M1 | B46 fixed first |
| F7 | **Defences** (D6) in a new module: `dp_gauss(clip C, noise z)` with C = median true-gradient norm on pilot targets and noise std z·C; `topk(p)` keeping the largest p % of entries per layer. Applied to the observed gradient only. Strength grid in config. | R2-W3 | noise 0 / p 100 % ≡ no defence (golden) |
| F8 | **DCBA removal** (D2) | — | presets, docs, `targets.dcba` |
| F9 | **Unrelated pairs**: also record the caption id in `target_selection.json` | X11 | |
| F10 | (**built 2026-12-16**, owner go) **Batch B > 1**: per-image ys / latents, per-pair CLIP, Hungarian matching on image LPIPS carrying the paired caption | R1-M6, M4 | L effort; X14 |
| F11 | (**built 2026-12-16**, owner go) **Trained victims**: load before the attack (B44); proxy trainer = central training with a contrastive (InfoNCE) loss (owner 2026-12-16; the per-pair loss collapses) for N epochs per dataset; checkpoints at "partial" and "converged" (by validation loss plateau); model state in the run record | R1-M6 | L effort; X15 |
| F12 | (optional) image-only client presets for 3 datasets (B31/B26) | R2-W1 option 2 | X12 |

---

## Phase D: EXPERIMENTS.md, the runbook

Rewrite `EXPERIMENTS.md` as a numbered runbook. For every experiment in §5, use this exact template:

```
## <XID> — <name>            Priority: <P#>   Paper: <table/fig>   Answers: <reviewer ids>
Why: <1–2 lines, from §5>
Needs: <XIDs that must be done first, features>
Cells: <table of axes> → <N jobs> (n targets × seeds)
Est. cost: <GPU-h on A100 / laptop, from X01>   Suggested machine: <profile>
Steps:
  1. python scripts/exp/plan.py --exp <XID>
  2. (laptop)  python scripts/exp/run_local.py --exp <XID> --machine laptop
     (Slurm)   python scripts/exp/make_slurm.py --exp <XID> --machine rmit_seg && sbatch slurm/<XID>_rmit_seg.sbatch
  3. python scripts/exp/status.py --exp <XID>
  4. bash scripts/exp/sync_back.sh <machine> --exp <XID>
  5. python scripts/exp/aggregate.py --exp <XID> && python scripts/exp/tables.py --table <id>
Done when: <criterion>
Decision after: <what the owner decides from it, if anything>
```

Start the file with three sections:
- **0. One-time setup per machine**: env, assets, data, sync code.
- **0.1 The daily loop**: status → launch → sync → aggregate.
- **Priority / dependency diagram**: P0 → P1 → P2 → P3 → P4 → P5.

---

## 4. Settings shared by all experiments (put in config, not scripts)

1. **Targets.** Evaluation ids: n per dataset = **`N_EVAL` (owner: 20 default, 10 fallback)**, same id rule on every dataset. Proxy ids for MSGI calibration are disjoint from the evaluation ids.
2. **Seeds.** Victim seed 0; attack seed 0. Optional seeds {1, 2} for X13 only, if budget allows.
3. **Budgets.** Set by X01 in `configs/attack/budget/calibrated.yaml`: image steps, text steps, restarts and early-stop rules per attack family (GAN-free / GAN). **The same budget applies across methods within a family, and GAN-free = GAN in total image steps (D4).**
4. **Subsets.** Read from `msgi_selection.json` (X05) per victim. Until X05 is done, use the paper's subsets (S0 / X01 / X02 only).
5. **CLIP / CWSF.** One config (D3); the schedule is whatever X02 selects.
6. **Hardware rule (from V8).** Default: all methods of one table run on **one GPU type**. If V8 shows drift ≪ the effect sizes, allow mixing but record the GPU type. Aggregation warns on mixing.

---

## 5. Experiment list (priority order)

Job counts assume N_EVAL = 20, 3 datasets, 1 seed, and d6 unless stated. Costs are filled in from X01.

### P0: smoke and checks
| XID | name | why | cells |
|---|---|---|---|
| S0 | Smoke on every machine | prove setup / sync / aggregate end to end on each machine | each attack × 1 target × short budget |
| K1 | CLIP mode confirm | V3: the CLIP term pulls toward the true image, not just the caption | IG+MMGIA, CXGIA × 2 targets |

### P1: calibration and MSGI (needed before any main run)
| XID | name | why (reviewer) | paper | cells |
|---|---|---|---|---|
| X01 | Budget + convergence calibration | old runs used oversized fixed budgets; sets the budgets / restarts / early stop for everything (also gives R1-m8 runtimes) | — (appendix line) | 5 attacks × 3 datasets × 2 targets at full budget with F1 traces, on d6 + 1 attack set on ResNet. Output: `calibrated.yaml` + convergence plot |
| X05 | Image MSGI probes | R1-M1: replace the visual-inspection choice with an automated proxy-LPIPS rule | Table V (d6) + Table VI (**ResNet** replaces d12) | candidate subsets × {d6, ResNet} × 3 datasets × proxy targets (5), short probes + converged reference on 2 targets (rank correlation) |
| X07 | MSGI transfer | R1-M1: does the selection made on proxy data hold on held-out evaluation targets / another dataset? | new Table "Automated MSGI" (auto vs default vs tuned, rank corr) | selected vs default vs best subsets on eval targets; reuse X05 runs where keys match |
| X06 | Text MSGI | R1-M1 / Table VII: which text gradients recover the caption fastest | Table VII | text subsets × {d6, ResNet} × {COCO, Flickr} × 5 targets |

### P2: method freeze
| XID | name | why | paper | cells |
|---|---|---|---|---|
| X02 | CWSF schedule ablation | R1-M3: is confidence scheduling better than simpler schedules? Tests the owner's warm-up intuition. **Picks the final CXGIA.** | Table XVI (extended) | GIFD+CLIP × schedules {none, constant, cosine_t, exp_conf, warmup_conf} + GIFD+MMGIA-quality × 3 datasets × N_EVAL/2 targets (10) |
| X04 | Generic-pull diagnostic | R1-M3 rationale: show CLIP sim rising while LPIPS worsens late, without decay | new Fig (trajectories) | analysis of X02 traces only (0 GPU) |

**Decision after X02:** the owner fixes the final schedule. It is then frozen in `cxgia.yaml`, and every later run uses it.

### P3: core results (the paper's main claims)
| XID | name | why | paper | cells |
|---|---|---|---|---|
| X13 | Main comparison | R2-W2, R1-M6 (n, stats), R1-M5 | Table VIII + Fig 1 | IG, IG+CLIP (MMGIA), GIFD, GIFD+MMGIA, CXGIA × 3 datasets × N_EVAL → 300 jobs |
| X09 | Leakage-channel factorial | R1-M2 (operational intrinsic/extrinsic, separability), R2-W1 (Δ_CLIP = extra channel) | Table VIII extended with rows/columns, or a compact new "Δ" table | extra cells beyond X13: IG+CLIP with the final schedule, GAN prior-only, GAN+CLIP prior-only × 3 × N_EVAL (others reused from X13) |
| X10 | Leave-one-out | R1-M5 (which component matters), R1-M7 (loss-term contribution) | new Table "Ablation" | CXGIA minus {MSGI, CWSF (→ constant), TV, patch} × 3 × N_EVAL (−CLIP = GIFD, reused) |
| X16 | Defence analysis | R2-W3; also R2-W2 (margin under harder settings) | new Table + Fig "LPIPS vs strength" | {IG, GIFD, CXGIA} × {DP z ∈ 3 levels, top-k p ∈ 3 levels} × 3 datasets × 10 targets |
| X11 | Unrelated-pair study | keeps R2's praised finding, now with numbers; R1-M2 separability evidence | Sec V-B (small table) | {IG, CXGIA} × {matched, k = 5} × {COCO, Flickr} × 10 targets |

### P4: sensitivity and robustness
| XID | name | why | paper | cells |
|---|---|---|---|---|
| X08 | Sensitivity sweep | R1-M7, R1-m7: weight sensitivity + selection guidance | Fig "sensitivity" + hyperparameter table | CXGIA × each of {λ_cross, λ_patch, λ_tv, α, τ (+θ_on)} × {0.1, 0.3, 1, 3, 10} × COCO × 5 targets, reduced budget |
| X18 | Architecture robustness | R1-M1 / R1-M3: the final method and the ranking hold on a differently organised victim | Table "ResNet victim" (replaces the old d12 comparison role) | X13's 5 attacks on ResNet × 3 datasets × 10 targets (patch term off) |

### P5: secondary (run if time; otherwise written limitations)
| XID | name | why | paper | cells |
|---|---|---|---|---|
| X17 | Depth (d12) | keeps Tables IX–XI ("depth as implicit defence") | Tables IX–XI | X13's GIFD, IG+CLIP, CXGIA on d12 × 3 × 10 |
| X14 | Batch B = 4, 8 | R1-M6, R1-M4 (aggregation proxy) | new Table | F10 built. {IG, IG+MMGIA, GIFD, CXGIA} × B {4, 8} × {COCO, Flickr}, batches of the 20 eval ids → 56 jobs (owner 2026-12-16) |
| X15 | Trained victims | R1-M6 | new Table | F11 built. {IG, IG+MMGIA, GIFD, CXGIA} × {partial, converged} × {COCO, Flickr} × 10 → 160 jobs (owner 2026-12-16) |
| X12 | Unimodal vs multimodal | R2-W1 option 2 | Table VIII column | needs F12 |

---

## 6. Paper table map (keep layouts; tables.py must emit these)

| paper item | fate | source |
|---|---|---|
| Table I (attack comparison) | keep; edit the DCBA column | text |
| Tables II–IV (notation) | keep; remove DCBA (Table III), fix ε / θ | text |
| Table V (MSGI image d6) | keep, + LPIPS columns + auto-selected marker | X05 |
| Table VI (MSGI image d12) | **becomes ResNet victim** | X05 |
| Table VII (MSGI text) | keep (d6 + ResNet) | X06 |
| Fig 4 (MSGI samples) | keep, regenerate | X05 |
| new: Automated MSGI | add | X07 |
| Unrelated pairs (text) | + small table | X11 |
| Table VIII + Fig 1 (main) | keep layout; + mean ± sd, significance, win rate; + factorial rows | X13, X09 |
| Tables IX–XI (depth) | keep if X17 runs, else remove + limitation | X17 |
| Tables XII–XV, Figs 5–6 (DCBA) | **remove** | — |
| Table XVI (CWSF evolution) | keep layout, extended to the schedule ablation | X02 |
| new: Leave-one-out | add | X10 |
| new: Defence | add | X16 |
| new: Sensitivity fig + hyperparameter table | add (appendix if long) | X08 |
| new: trajectory fig (λ, CLIP sim, LPIPS) | add | X04 |
| new: loss-magnitude fig | add | F1 traces from X13 |
| new: ResNet robustness | add | X18 |
| new: complexity table | add (analytical + measured runtimes from X01) | X01 |

---

## 7. Phase reports (what to send back each time)

- **After A:** V1–V8 table, K1 summary, a list of fixes made (with ledger ids), owner questions.
- **After B:** S0 results on laptop + 1 RMIT machine; the exact setup commands that worked on each machine type; anything machine-specific (offline nodes, CUDA arch issues).
- **After C:** the feature table with tests, plus a λ(t) plot per schedule (F2).
- **After X01 (owner runs it, using the new runbook):** the calibrated budgets, then the **full job-count and GPU-hour table per experiment and per machine type** from `plan.py` + `status.py`. The owner uses it to cut scope.
- Keep every report under ~2 pages of tables.

## 8. Open owner questions (answer before or during Phase A)

1. `N_EVAL`: 20 (recommended) or 10?
2. ResNet victim: `resnet18_full` (default) or `mome_resnet18_small`?
3. CENSOR in X16: only if cheap (default) or required?
4. Which RMIT clusters is the owner registered on (SCT / SEG / Cyber / AI booking)? Do compute nodes have internet?
5. Is AWS g4/g6 access already set up (keys, AMI, region)?

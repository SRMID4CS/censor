# REPO_PRACTICES_TRANSFER — engineering, config, experiment and documentation practices

Status: v1.0 (2026-11-26) · Scope: **any** gradient-inversion (GI) research repo · Self-contained.
Workflow: **phased** (§1). Every phase is split into *report* (no code changes) → *apply* (after
explicit confirmation).

This document defines a set of practices and gives a migration plan for bringing an existing,
multi-author research codebase up to them. It assumes nothing about the target repo beyond:
Python + PyTorch, a GI attack (dummy input optimized so its gradient matches a shared gradient),
one or more victim models, and experiments that produce reconstructions and metrics. Where an
example is needed it uses generic GI vocabulary (victim, target, prior, defence, ceiling); the
`<placeholders>` are for the target repo to fill.

**How to use it.** Put it in the target repo as `docs/REPO_PRACTICES_TRANSFER.md`. Point the
repo's `CLAUDE.md` at it for the duration of the migration (§12.1). Work through §1 in order.
§2–§10 are the rules; §11 is the template appendix; §12 is the agent-facing working protocol.
Once a rule is adopted, its short form goes into the target repo's core docs (§2) and this file
becomes a historical reference.

---

## Contents

0. Principles (the why behind every rule)
1. The migration plan — Phase 0 → 1 → 2 → 3
2. Documentation system
3. Configuration style
4. Experiment style and naming
5. Verification gates and correctness
6. Model agnosticity and interfaces
7. Code style and clean-code rules
8. Testing
9. Reproducibility and fairness
10. Roadmap seed — items to carry into the target repo's `ROADMAP.md`
11. Templates (core docs, feature doc, config headers, gates, tests)
12. Working protocol for LLM agents

---

## 0. Principles

Every rule below follows from one of these. When a situation is not covered, reason from them.

1. **A wrong number that looks plausible is the worst failure mode.** GI attacks still converge
   and metrics still populate when a contract is violated (wrong split, wrong normalization,
   mismatched model mode, wrong target set). So claims a result rests on are *asserted before
   compute*, not audited after (§5).
2. **Correctness over instrumentation.** An audit reports whether the implementation is correct.
   Do not add warnings, guard rails or diagnostic fields for edge cases whose effect averages out
   over many targets. Reserve changes for things that make a *reported number* wrong. Stale
   documentation is always in scope.
3. **Single source of truth.** Every fact (a preprocessing config, a split, a checkpoint geometry,
   a label map, a transform) has exactly one definition. Everything else reads it — never a copy,
   never a hardcoded duplicate.
4. **Orthogonal axes, not combinatorial presets.** A run is one choice per independent axis
   (§3). Invalid combinations are hard errors.
5. **Comparisons are controlled experiments.** When two methods are compared, everything they
   share is held identical, so a measured gap is attributable to the one thing that differs (§9).
6. **Defaults are back-compatible.** A new knob's default reproduces the previous behaviour
   bit-for-bit (or to a stated tolerance), proved by a test (§8).
7. **Fail loudly, fall back loudly.** No silent fallback, no silent reinterpretation of a config.
   Either raise with an actionable message, or warn on stdout and record that the run lost a
   claim.
8. **Docs are part of the code.** Every change updates the doc that owns it, at the end of the
   change (§2.4).

---

## 1. The migration plan

The target repo has multiple authors, manual edits and probably latent bugs. The plan separates
*restructuring* from *changing results*, so that every numeric change in the history can be
attributed to exactly one deliberate decision.

```
Phase 0  Survey + golden baseline        (no code changes beyond docs + a capture script)
Phase 1  Behaviour-preserving refactor   (outputs identical to the golden baseline)
Phase 2  Bug fixes                       (each fix = one deliberate, measured numeric change)
Phase 3  New features                    (feature-doc driven, additive)
```

Never mix phases in one commit. A Phase-1 commit that changes a number is a bug in the refactor,
not a fix.

### 1.1 Phase 0 — survey, documentation skeleton, golden baseline

**0a. Survey (report only).** Produce a written report covering:

- Entry points (scripts / CLIs) and what each produces.
- Config system in use (or ad-hoc argparse/constants), every config key and its consumer.
- Model definitions, how a model is selected, and every place a shape/dimension is hardcoded.
- Data path: datasets, splits, target selection, preprocessing per modality, where each
  preprocessing parameter is defined (flag duplicates).
- The attack loop: gradient computation (true and dummy), the matching objective, regularizers,
  optimizer, restarts, any prior/generator.
- Outputs: directory layout, file names, CSV schemas.
- RNG usage: every seed, every unseeded draw, the order of draws.
- **Suspected bugs**, each with file:line and a one-line hypothesis. *Do not fix them.* They go
  into the Phase-2 ledger (§1.3).
- Duplicated logic and dead code paths (candidates for Phase 1 consolidation).

**0b. Documentation skeleton.** Create the five core docs and `docs/` index from the templates
in §11 (§2 explains each). Fill `MAIN_CONTEXT.md` glossary + approach from the survey; fill
`ROADMAP.md` with the status snapshot, the Phase-2 bug ledger and the §10 roadmap seed.

**0c. Golden baseline capture.** Before touching code:

1. Tag the current commit: `git tag pre-refactor-baseline`.
2. Choose a **golden set**: a handful of smoke configurations that together exercise every
   branch that will be refactored (each attack type, each modality combination, each victim
   family, each defence, each prior mode). Few targets, few steps — minutes, not hours.
3. Run each on **CPU** with determinism forced:
   ```python
   torch.use_deterministic_algorithms(True)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False
   # env: CUBLAS_WORKSPACE_CONFIG=:4096:8 if any CUDA path is unavoidable
   ```
4. Record per golden run, into `golden/<run_name>/` (gitignored or LFS, never deleted):
   - the resolved config;
   - the true gradient per target: per-tensor `sha256` of the bytes + shapes + norms;
   - the dummy-input init tensor (or its hash) per target and trial;
   - the loss history (every step);
   - the final reconstruction tensors;
   - every metrics table;
   - the RNG state (`torch.get_rng_state()` hash) after model construction and after the attack.
5. Write `scripts/verify_refactor_equivalence.py <golden_dir> <new_run_dir>` that diffs all of
   the above and prints a PASS/FAIL table (template §11.8). Run it once against a re-run of the
   *unchanged* code to establish the noise floor (it should be exactly zero on CPU; if not, find
   the nondeterminism first and record it).

**Gate to leave Phase 0:** golden set captured; equivalence script reports zero diff on a
re-run of unchanged code; survey report and bug ledger reviewed by the owner.

### 1.2 Phase 1 — behaviour-preserving refactor

Goal: the repo follows §2–§9 structurally, and **every golden run is identical** to its
pre-refactor capture.

**Allowed in Phase 1:**

- Moving code into the module layout of §7.1; renaming functions, classes, files.
- Introducing the config hierarchy (§3) — with the *values* the old code used as defaults, even
  where they look wrong.
- Introducing registries and uniform interfaces (§6) that dispatch to the same constructors.
- Consolidating duplicated logic **only when the duplicates are provably identical**. If two
  copies differ, keep both behaviours behind one function with an explicit mode, and log the
  divergence in the bug ledger.
- Deleting code that is unreachable from every entry point (prove it: grep + coverage on the
  golden set).
- Adding gates that *pass* on the current behaviour (§5). A gate that would fail on current
  behaviour has found a bug: ledger it, and ship the gate in Phase 2 with the fix.
- Adding the run-folder naming, config snapshot, logs and reports of §4 — these add files, they
  change no number.
- Writing tests (§8), including characterization tests that pin current behaviour.

**Forbidden in Phase 1:**

- Changing any default value, any formula, any loss weight, any preprocessing parameter.
- Changing the **RNG consumption order**: the number, shape, dtype, device and order of every
  random draw. Moving a `torch.randn` before a model construction changes every subsequent
  number. If a refactor must reorder construction, isolate the moved draws in their own
  `torch.Generator` *only if* the golden diff confirms identity — otherwise don't reorder.
- Changing parameter registration order in models (`named_parameters()` order is the gradient
  currency's order; it changes layer selection, flattening and anything positional).
- Changing floating-point operation order in the attack objective (summation order changes bits).
- Changing output **schemas** in place. New files and new columns may be added; existing ones
  keep their names and values until Phase 2 (or carry an explicit, documented rename map).
- Fixing bugs — including obvious ones. Ledger them.

**Procedure:** small commits, each followed by the equivalence script on the affected golden
runs. A commit is done only when the diff is zero. Record the check in the commit body
(`golden: 7/7 identical`).

**Gate to leave Phase 1:** all golden runs identical; test suite green; core docs describe the
refactored structure; the bug ledger is complete.

### 1.3 Phase 2 — bug fixes (deliberate numeric changes)

The bug ledger lives in `ROADMAP.md` (template §11.3) — one row per bug: id, symptom, evidence,
root cause (if known), affected outputs, status.

For each fix:

1. **Report first:** reproduce, measure, propose the fix and its expected numeric effect.
2. **Apply:** one bug per commit. Add the test that would have caught it. If a gate was deferred
   from Phase 1 because it fails on buggy behaviour, it ships in this commit.
3. **Re-baseline:** regenerate the affected golden runs and record *before → after* numbers in
   the ROADMAP "Completed" entry, with the cause stated (template in §11.3). State explicitly:
   "applies to new runs only; pre-fix outputs keep the old numbers".
4. If a fix changes a default, the old behaviour stays reachable by config when it is needed to
   reproduce published/old results (e.g. a `legacy` mode), and the docs say which one is which.

Root-cause before patching. A fix that suppresses a symptom (clamping, a fudge constant) without
a measured cause is not a fix; record it as a mitigation and keep the bug open.

### 1.4 Phase 3 — new features

Every feature starts as a feature doc in `docs/FEATURE_<name>.md` (template §11.6), is
implemented through the two-phase report → apply protocol (§12.2), and ends with the core docs
updated. Features are additive: new config keys default to the old behaviour, new outputs are new
files or new columns.

---

## 2. Documentation system

### 2.1 The five core docs (repo root)

Together they must be **sufficient for development** — nobody should need to open `docs/` to work
on the code. Each has one job; content lives in exactly one of them.

| File | Job | Primary reader | Answers |
|---|---|---|---|
| `README.md` | Overview: what the project is, environment, quick start, doc map, datasets | Humans | "What is this and how do I run one thing?" |
| `MAIN_CONTEXT.md` | Research context and design concepts — **implementation-agnostic** | LLM agents + humans | "What are we doing and why is it designed this way?" |
| `ROADMAP.md` | Status: done / in progress / deferred; implementation steps; bug ledger; output layout | LLM agents + humans | "What state is it in and how is it built?" |
| `USAGE.md` | Copy-paste commands, config key tables, model registry, metrics, output files | Humans | "What exactly do I type, and what do I get?" |
| `EXPERIMENTS.md` | The run grid, prep steps, the lettered run matrix, the reporting checklist | Humans | "Which runs make up the result, in what order?" |

Cross-referencing rule: each doc opens by saying what it is *not*, and where that lives.
("The run matrix and copy-paste commands. For *how* the pipeline works see `USAGE.md`; for *why*
see `MAIN_CONTEXT.md`.")

### 2.2 `docs/` — feature and hand-off docs

- `docs/README.md` is an index table: **Doc · What it is · Read it when**.
- `docs/FEATURE_<name>.md` — one per feature (template §11.6). Larger, multi-part designs may be
  `docs/<NAME>_SPEC.md`; same structure.
- Hand-off docs (cross-repo contracts, schemas verbatim), paper notes (`BASELINE_<n>_<paper>.md`),
  design briefs.
- **Summaries go up, never copies.** When a feature doc becomes load-bearing for daily work, a
  short summary is folded into the core doc it belongs to, with a pointer back. The full
  derivation stays in `docs/`. A core doc never duplicates a feature doc's content.
- A core doc's last section is "Where the detail lives": a table **Need → Doc**.

### 2.3 Writing style

- **Audience-aware.** `MAIN_CONTEXT.md` is written to be usable by LLM agents: glossary first,
  definitions before use, every term used consistently afterwards.
- **What/why vs how is a hard boundary.** `MAIN_CONTEXT.md` explains concepts and the reasoning
  behind design decisions without file paths except where a name *is* the concept. File maps,
  step lists and config keys go to `ROADMAP.md` / `USAGE.md`.
- **State the reason with the rule.** "Never zero-pad in feature space — the log floor is the
  silence value, not 0." A rule without its reason gets "fixed" by the next author.
- **Name the trap.** When something is easy to get backwards, say so explicitly ("One size note
  that is easy to get backwards: …"; "Pair by `z`, never by `C`").
- **Bold the load-bearing claim** in a paragraph; don't bold decoration.
- **Numbers carry their measurement.** "~90% of the error was a global affine (measured with
  `scripts/diag_x.py` on the smoke set)", not "most of the error".
- **Prose over bullet soup** for design reasoning; tables for anything with ≥3 parallel
  attributes (config keys, files, metrics, run matrices).
- **Status is explicit and dated.** Spec docs carry a status line (`DRAFT v0.2 (YYYY-MM-DD)`,
  `IMPLEMENTED`), absolute dates only.
- **Decisions awaiting the owner** are flagged inline as a blockquote: `> OWNER: this is the one
  default to confirm …` — removed once decided and moved to "Locked decisions".
- **Pick one spelling** for config keys and state it once if prose differs (e.g. prose
  "defence", keys `defense`).
- Headings: `##` for numbered top-level sections in specs (`## 3. …`), sentence-case otherwise.

### 2.4 Maintenance protocol

| When | Update |
|---|---|
| End of every implementation day | `ROADMAP.md`: completed today, open issues, next 3–5 ordered tasks, ≥1 command that works now with expected behaviour, config/schema changes (added/renamed keys) |
| Pipeline **design** changes | `MAIN_CONTEXT.md` |
| A command, config key or output changes | `USAGE.md` (and `EXPERIMENTS.md` if the run matrix moves) |
| Goals or defaults change | `README.md` |
| A feature ships | Its feature doc gets an "As implemented" section (§11.6); one-line summary folded into the owning core doc |

The ROADMAP "Completed" entries are written as a changelog of *decisions*: what changed, the
symptom that prompted it, the measured cause, the fix, its measured effect, and what it does not
change (template §11.3).

---

## 3. Configuration style

The examples use Hydra + OmegaConf (recommended). The rules apply to any hierarchical config
system.

### 3.1 Hierarchy and composition

- One **root config per entry point** (`configs/default_<entry>.yaml`), whose header comment lists
  the axes, their choices, and one example command.
- **Config groups = orthogonal experiment axes.** A run is one choice from each group; each group
  is independently overridable from the CLI. Typical GI axes:

  | Group | Decides | Example choices |
  |---|---|---|
  | `attack=` | the search | `<baseline_attack>`, `<prior_attack>`, `<ceiling>` |
  | `targets=` | corpus + frozen target set + every per-corpus fact | `<ds>_<n>`, `<ds>_smoke` |
  | `model=` | the victim | one file per registered architecture / ablation |
  | `defense=` | the client-side gradient transform | `none`, `dpsgd`, … |
  | `dataset=` | loader + label space defaults | one per corpus |

- **Defaults order is load-bearing and commented.** `_self_` first; groups that pin facts for
  others come after the groups they override (e.g. `targets` after `dataset`, so a target set can
  pin its corpus; `defense` last, so it can override a shared objective for every attack).
- `experiment=` is **reserved for presets that are not a point in the grid** (a faithful paper
  replication on a different front end, a deliberate cross-dataset pairing). It is not a dumping
  ground for "my run".
- Group files that change root-level keys use `# @package _global_` and override other groups via
  `defaults: - override /<group>: <choice>`.
- **Per-corpus facts live together.** The target-set config pins the corpus, the target folder,
  the count, the victim's label space and the matching checkpoint(s) — so a checkpoint can never be
  silently paired with the wrong dataset. A preflight gate asserts the pairing anyway (§5).
- Secondary entry points (training, calibration, rescoring) mirror the same grid idea with their
  own groups (`victim_data=`, `victim_defense=`), reusing shared groups (`model=`) where the axis
  is the same.

### 3.2 Every config file has a header comment

```yaml
# @package _global_
#
# <GROUP> = <CHOICE> — <one-line what>.
#
# <WHY it exists / what question it answers; what it pairs with; what is deliberately NOT here
#  and where it lives instead.>
#
#   python scripts/run_<entry>.py <group>=<choice> <other>=<x>
#   python scripts/run_<entry>.py --multirun <group>=<choice> <key>=v1,v2,v3   # sweep form
#
# <Calibration / prerequisites: "CALIBRATE X FIRST — the values below are NOT universal".>
```

### 3.3 Every key has an inline comment

- **Allowed values** as `a | b | c`; **units**; and **why the default is what it is** (with its
  source: a paper, a measurement, a sweep).
- **Sweep anchors** are labelled `# SWEEP ANCHOR` and are held identical across compared methods.
- **`null` = auto-resolve**, and the comment says exactly what it resolves to and where
  (`# null = AUTO-RESOLVE (see src/<mod>.py::resolve_<x>): …`). The resolver logs the resolved
  value and warns loudly on any fallback. An explicit value overrides.
- Values that are facts of an external artifact (checkpoint geometry, normalization constants,
  vocabulary size, image size, sample rate) are **never** written in a config by hand — they are
  read from the artifact's sidecar/metadata. The config may carry an `expect_*` key that a gate
  checks against the artifact.
- Keys kept only for compatibility say so (`# kept for <module> compat; use <new_key> instead`).
- Commented-out alternative blocks are allowed in presets only when they document a deliberate,
  named alternative (`# the paper's Euclidean objective:`), never as leftovers.

### 3.4 Validation and hard errors

- Each subsystem has a `validate_<subsystem>_cfg(cfg)` called at startup, raising `ValueError`
  with the offending key, value and allowed set.
- **Invalid combinations are hard errors, by design**, listed in `EXPERIMENTS.md` §1 with the
  reason (e.g. a ceiling run that computes no gradient + a gradient defence; a prior that cannot
  emit the selected feature format).
- Two meanings never share one layout silently: if two options would write into the same
  directory structure with different semantics, enabling both is a hard error.

### 3.5 Config naming conventions

- Dotted, lower_snake paths grouped by subsystem: `data.*`, `data.<modality>.*`, `model.*`,
  `attack.*`, `attack.prior.*`, `attack.defense.*`, `vocoder.*`/`decoder.*`, `evaluation.*`,
  `logging.*`, `experiment.*`, `training.*`.
- Booleans are `enabled` inside their block (`attack.defense.enabled`), not `use_x` at the root.
- Per-metric toggles: `evaluation.implemented.<metric>: true|false`; reserved-but-unimplemented
  columns under `evaluation.provision_only.*`; a single sentinel `evaluation.na_value` for N/A.
- A target-selection block is the **single authoritative selector** (`data.targeting.*`); no second
  cap elsewhere.

---

## 4. Experiment style and naming

### 4.1 Run-folder naming

```
outputs/<name_prefix>_<dataset>_<abbr-value>_<abbr-value>..._<YYYYmmdd_HHMMSS>_<git_short_hash>/
```

- `name_prefix` is set by the attack group (`<baseline_attack>`, `<prior_attack>`, `<ceiling>`).
- `experiment.naming_keys` maps config paths → short abbreviations; **each group adds its own**
  headline knobs (the prior group adds `latent_space: lat`, the defence group adds `type: def` and
  its swept knob), so the folder name shows exactly what the run varied:
  ```yaml
  experiment:
    naming_keys:
      model.architecture: arch
      data.targeting.number_of_targets: n
  ```
- Segments are sorted by config path (deterministic), values sanitized for filenames.
- Two paired runs differ **only** in their prefix — the folder names themselves show the comparison.
- The generated name is written back into the saved config (`experiment.name`) so the snapshot is
  self-documenting. No git → `nogit`.
- Derived, non-attack artifacts (trained-victim caches, calibration) use their own explicit
  pattern including every axis that would otherwise collide:
  `<cache_root>/<dataset>_<arch>_<defence-tag>_seed<seed>/`. Smoke runs that violate a contract on
  purpose get a loud suffix (`_SMOKE-<what>`) and are refused by downstream consumers.

### 4.2 What every run directory contains

| File | Content |
|---|---|
| `config.yaml` + `config.txt` | the fully resolved config (diffable) |
| `experiment.log` | stdout + stderr tee'd for the whole run |
| `runtime_report.json` | start/finish timestamps, total and per-epoch seconds — written in a `finally`, so a crashed run still records its cost; bookkeeping failures never mask the run's own error |
| `target_selection.json` | the attacked sample ids **in order**, with per-group (e.g. per-speaker/per-class) counts — "same targets" is something two runs can be diffed on |
| `<subsystem>_report.json` | one per subsystem that transforms data in a way a reader must audit (e.g. a defence report: gradient norms before/after, fraction zeroed, cosine true-vs-defended; written even when the subsystem is disabled) |
| `<sid>_gt*.<ext>` | ground-truth artifacts, saved once at the root |
| `epoch_<k>/` | per-epoch reconstructions, per-sample CSV, averaged CSV, loss curve + `loss_history.json`; `b<batch>/` subdirs for multi-sample batches; `intermediate/step_<NNNNN>_*` if periodic saving is on |
| `metrics_epoch_summary_<SUF>.csv` | one row per epoch × variant (× decoder suffix) at the root |

`epoch_<k>` has exactly one meaning per run type, documented in `ROADMAP.md` "Standard output
layout".

### 4.3 Metrics tables

- **Per-sample CSV** (`sample_metrics_<SUF>.csv`): one row per sample per decoding path, with
  identity columns (`sample_id`, `variant`, decoder/vocoder suffix, feature type …) before metric
  columns.
- **`variant` column** distinguishes the attack from its ceilings in the *same* table:
  `attack`, `upper_bound` (ground truth through the output pipeline, no attack — separates pipeline
  degradation from attack degradation), and any prior-capacity ceilings (`upper_bound_<space>`).
- **Averaged CSV** (`metrics_avg_<SUF>.csv`): one `AVG` row **per variant**, ordered attack →
  prior ceilings → pipeline ceiling, so a mean is read straight against the ceilings beneath it.
- **One schema** across all run types; non-applicable or disabled metrics carry the sentinel
  (`evaluation.na_value`), never a missing column. Reserved columns exist before their metric does.
- **Schema changes are additive only.** A metric with different semantics gets a new column name,
  not a reused one. A renamed/redefined metric is a Phase-2 item with a stated cutover.
- Metric hygiene rules (compare only the real region, never padding; compare against the exact
  ground truth the victim saw; both sides in the same space; normalize gain before
  waveform/pixel-domain metrics; proportions get binomial (Wilson) CIs, continuous metrics get SD)
  are written down in `MAIN_CONTEXT.md` "Metrics hygiene" and enforced in code.

### 4.4 Targets are a property of the folder, not the run

- Target sets are **prepared once** by a prep script with a seeded, stratified draw (balanced over
  identities *and* content classes) and **frozen**: never re-prepped. The folder is the source of
  truth; its config only points to it.
- The prep writes a manifest into the folder (source corpus, split seed, which side of the split,
  the held-out ids it was drawn from, counts, prep command). Gates read it (§5).
- The experiment seed does **not** participate in target choice, so different attack seeds invert
  the identical targets.
- If the attack takes a prefix of the folder, the folder order is load-bearing: the loader
  interleaves across identities so a reduced-budget run is a fair sample, not a corner.

### 4.5 `EXPERIMENTS.md` structure

1. **The grid** — table of groups/choices/what each decides, one example command, the hard-error
   combinations with reasons, run-folder name examples.
2. **Prep once** — the exact prep commands for every frozen folder, then the pipeline round-trip
   check ("rung 1") that must pass before anything downstream is trusted.
3. **The run matrix** — lettered blocks (A — ceilings first; B — undefended; C — training/utility
   axis; D — defended/headline; E… secondary axes), each with: what it answers, a copy-paste
   command block, and run ids (`A1`, `B2`, …) referenced from figures/tables.
4. **Minimum publishable set** — the smallest subset of run ids that supports the headline claim.
5. **Before reporting anything** — the checklist (§9.3).

### 4.6 The validation ladder

Read every attack number against ceilings, and run the ceilings first:

- **Rung 1 — pipeline round trip.** Ground truth → every preprocessing/normalization/embedding step
  → inverse → output decoder. No attack. Must be lossless / perceptually intact. Isolates the
  data contract from the attack.
- **Rung 2 — prior capacity ceiling** (if a generative prior is used). Fit the prior's latent
  *directly* to the known target (no victim, no gradient). Same pipeline, one term swapped. Gap to
  rung 2 = the attack's failure; rung 2 itself = the prior's failure. **An attack beating rung 2
  means the pipeline is mis-wired.**
- **Rung 3 — the attack.**
- Implement ceilings as *the same pipeline with one term swapped* (`attack.objective=direct_fit`),
  sharing loaders, metrics and CSV schema, so the comparison has no incidental differences.

### 4.7 Sweeps

- Sweeps are `--multirun` over a config key; the swept key is in `naming_keys`.
- Grids are written in the config header and in `EXPERIMENTS.md`; paired branches use the *same*
  grid and the *same* subsystem seed.
- Sweep a dimensionless knob when one exists (e.g. noise multiplier `z`, not absolute `σ = z·C`);
  derived quantities are logged, not swept.
- A sweep's ladder includes a "no visible effect" anchor and a "fully destroyed" anchor, verified
  in the run reports.
- Calibration that a sweep depends on (clip norms, scales) is a separate, documented pilot script
  whose output is recorded, never a hand-copied constant without a source.

---

## 5. Verification gates and correctness

### 5.1 What a gate is

A **preflight gate** is an assertion of a claim the result rests on, executed **before any
compute**, that raises if the claim is false. Gate the claim, not the symptom. Typical GI gates:

| Gate | Claim |
|---|---|
| id-disjoint targets | every target identity is in the held-out side of the split the prior/encoder was trained without |
| target provenance | the target folder's prep manifest says it came from that split |
| checkpoint ↔ dataset | the loaded prior/encoder was trained on the dataset the config claims |
| victim not trained on targets | a trained victim's recorded train split excludes every target |
| victim input representation | the tensor the victim consumes is in the expected space (e.g. physical, not normalized) |
| mode consistency | true and dummy gradients are computed under the same model mode/statistics |
| re-entry exactness | intermediate-layer injection reproduces the full forward bit-for-bit |
| round-trip identity | a transform/inverse pair is the identity at the no-compression setting |
| no-op regression | a disabled feature returns *the same object* / consumes RNG identically |

### 5.2 Rules

- **Gates run on every run that makes the claim**, including the baseline (the baseline is half
  of every comparison; its targets need the same proof).
- **Check against independent records.** When two records can each establish a claim (the target
  folder's manifest *and* the checkpoint's sidecar), check both — neither implies the other.
- **Assert contracts from both sides.** The consumer asserts its inputs were produced under the
  contract; the producer asserts its outputs satisfy it.
- **A gate that can be downgraded** has an explicit config flag (`assert_<claim>: true` default).
  When downgraded, the run prints a WARNING that says which claim the run **no longer supports**,
  and the run's outputs should carry that fact (config snapshot at minimum).
- **Gate output format** (grep-able, one line per gate):
  ```
  [gate] <claim> PASSED — <evidence: counts, first ids, which record was checked>
  [gate] WARNING: <claim> check FAILED but was downgraded by <flag>. This run reports NO <claim> number.
  [preflight] <measured quantity> = <value> (<threshold/context>)
  ```
- **Failure messages are actionable**: an UPPERCASE headline naming the gate, *what* failed (count
  + first ≤20 offenders), *why it matters* (which result it invalidates), and *how to fix* (the
  exact command or flag).
  ```python
  raise RuntimeError(
      f"HELD-OUT ASSERTION FAILED — {len(bad)} target id(s) {bad[:20]} are NOT among the "
      f"{len(held)} held-out ids in {source}. Every id-disjoint number would be invalid. "
      "Re-prep targets with scripts/prepare_targets.py (it reads the held-out list from the sidecar)."
  )
  ```
- `ValueError` for invalid configuration; `RuntimeError` for violated runtime claims.
- A fallback (missing sidecar, missing field) is a loud, single-line warning that names the
  fallback value and the consequence — never silent, never hardcoded as if it were the real value.

### 5.3 Standalone gate scripts

Contracts between pipeline stages (a cached-model directory, a prepared target folder, a
transform pair) get a `scripts/check_<thing>_gates.py` or `scripts/verify_<thing>.py`:

- Module docstring lists every gate, numbered, with the failure it catches and **why it is
  otherwise silent**.
- Each gate prints `[PASS] / [FAIL] / [WARN] <name>: <detail>`; `WARN` is used when a gate cannot
  be verified on the available data (it must not report a false PASS).
- Exit code non-zero on any FAIL, so it can gate a sweep in a shell script.
- Run it "after producing, before spending compute on a sweep".

### 5.4 Correctness checks that make "unchanged" a property of the code

End-to-end byte diffs of GPU runs cannot establish that a path is unchanged (§9.2). So when a
feature adds a branch, the *old* branch is guarded structurally:

- dispatchers return the identical object under the old setting (`f(x, cfg) is x`);
- the old path calls the same primitive (e.g. plain in-place clamp, not a new wrapper);
- RNG consumption under the old setting has the same shape, order and count (assert the RNG state
  hash after the draw).

---

## 6. Model agnosticity and interfaces

### 6.1 Registries

- Victims (and priors, decoders, defences, metrics) are selected **by name** from a registry:
  `REGISTRY: dict[str, Callable[[DictConfig], nn.Module]]`, `builder(cfg) -> module`. The registry
  key equals the config value (`model.architecture`).
- Adding a model = one builder + one config file under `configs/model/` + one row in the
  `USAGE.md` registry table. No `if arch == ...` chains in the attack code.
- Ablations of an architecture are separate model config files that set the same `architecture`
  and override one knob (e.g. `head: flatten`), adding that knob to `naming_keys`.

### 6.2 Uniform interface

Every registered victim exposes the same surface, so metrics and attacks work on all of them:

- `forward(x) -> logits` on the documented input shape;
- `extract_embedding(x) -> (B, D)` (penultimate activation) for embedding-distance metrics;
- for multimodal victims: a documented input structure (e.g. a dict `{modality: tensor}`), one
  per-modality encoder/adapter behind a common fusion interface, and an explicit statement of
  which parameters' gradients are shared.
- Shapes are **inferred, not hardcoded**: flatten/projection dims come from a dummy forward at
  construction on the configured input shape (gradient-identical to a hardcoded layer of that
  size), and the inferred size is logged at INFO.
- The input shape is resolved from the configured preprocessing by default, with an explicit
  override key.

### 6.3 Modality-agnostic core, modality-specific edges

- The attack core (gradient computation, matching objective, gradient selection, defences,
  restarts) operates on a single **gradient currency** — e.g. `OrderedDict[name -> Tensor]` in
  `named_parameters()` order — and never inspects the modality.
- Modality specifics (feature extraction, normalization, decoding to a human-inspectable output,
  modality-native regularizers, modality-native metrics) live at the edges behind small interfaces.
- Defences act on the gradient only, after the true gradient is computed and **before** the
  attacker's layer selector (the attacker selects over what was actually sent).
- **Preprocessing is dictated by the pretrained component that consumes or produces it** (a
  tokenizer, an image processor, a vocoder, a generator). Use that component's own preprocessing
  function; never re-implement it with another library — conventions differ silently.
- Each modality has exactly one definition of each transform (one normalization, one inverse). Two
  definitions of "the same" transform is a bug waiting for a mismatch; consolidate (Phase 1 if
  identical, Phase 2 if not).

### 6.4 Ablation knobs

- An architectural ablation is a `model.<knob>` whose **default is the published architecture,
  bit-identical** to the pre-knob code (proved by a frozen-copy test, §8.2).
- Replacement layers introduced by an ablation draw their init from a **dedicated RNG stream**
  (a context manager that forks/restores the global RNG), so default and ablated victims share every
  other weight and the attack's inits at the same seed.
- Normalization-layer policy (BatchNorm statistics etc.) is **one config key applied at every
  gradient site** — true and dummy gradients must be gradients of the same function. On models
  where a policy is a no-op, it is disabled with a warning, not silently added as zero.

---

## 7. Code style and clean-code rules

### 7.1 Layout

```
configs/                      # Hydra groups (§3)
src/
  config/                     # parser: compose, validate, seed, run-folder, snapshot
  data/                       # loaders, dataset specs (id parse, label maps), target selection
  <modality>/                 # per-modality features, transforms, decoders, regularizers, viz
  models/                     # victims + registry; vendored third-party models in their own subpackage with LICENSE
  gradients/                  # true gradient, dummy gradient, matching closure
  attack/                     # optimizers per attack, priors, defences, gradient selectors, gates
  evaluation/                 # metrics + CSV writers
  training/                   # victim training + checkpoint cache contract
  utils/
scripts/                      # thin entry points: run_*, prepare_*, train_*, verify_*, check_*_gates, plot_*, pilot_*
<tool>/                       # standalone post-hoc tools as packages (python -m <tool>), e.g. rescore/, calibration/
tests/<feature>/              # pytest, one folder per feature/tool
docs/
```

Entry-point scripts are thin: compose config → setup → gates → loop → write outputs. Logic lives
in `src/`.

### 7.2 Python conventions

- `from __future__ import annotations` at the top of every module; full type hints; PEP-604 unions
  (`dict | None`); `TypeAlias` for domain currencies (`GradDict`).
- `pathlib.Path` everywhere; files written with explicit `encoding="utf-8"`.
- `logger = logging.getLogger(__name__)` in library modules; `print` with bracketed tags
  (`[gate]`, `[preflight]`, `[<subsystem>]`) for run-level status lines that must appear in
  `experiment.log`.
- Module constants `UPPER_SNAKE`; private helpers `_leading_underscore`; dataclasses for runtime
  metadata.
- Scripts: `PROJECT_ROOT = Path(__file__).resolve().parents[1]` inserted into `sys.path`;
  `argparse.ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)` so
  the docstring is the `--help`.

### 7.3 Function naming vocabulary

| Prefix | Meaning |
|---|---|
| `build_*` / `_build_<arch>` | construct from config (registry builders) |
| `resolve_*` | turn a config value (incl. `null`/`auto`) into a concrete value, logging the result |
| `validate_*_cfg` | check config, raise `ValueError` |
| `assert_*` | preflight gate, raise `RuntimeError` |
| `verify_*` | correctness check returning a measured error, raising past a tolerance |
| `apply_*` | apply a transform (e.g. `apply_defense(g, cfg, …)`) |
| `describe_*` | one-line human-readable summary printed at run start |
| `report_*` | compute + write a `*_report.json` |
| `compute_*` | pure computation |

### 7.4 Docstrings and comments

- **Module docstrings explain the design**: what the module is, the key decision(s) and *why*, the
  locked contract it implements (with a pointer to the spec section), and what it deliberately
  does not do.
- Function docstrings: what it returns, the claim it enforces, and why it matters if violated.
- Comments explain **why**, never what. Measurements in comments carry their source.
- Section banners inside long functions: `# ── <Stage name> — <scope> ──`.
- No commented-out code except documented alternatives in config presets (§3.3).

### 7.5 Clean-code rules specific to research code

- **No hardcoded facts** that belong to an artifact (shapes, ranges, offsets, vocab sizes) — read
  them from its sidecar/metadata.
- **One definition per concept** (§0.3). Remove dead alternative paths once a single definition
  wins, and record the removal and its reason in `ROADMAP.md`.
- **Reuse shared machinery unchanged** across attack variants (the matching closure, selectors,
  defences). A variant that needs a change to shared code makes it once, for everyone, behind a
  config key whose default is the old behaviour.
- **Independent RNG streams** for independent concerns (target choice, init, defence noise,
  ablation layers), each derived from the experiment seed + the identifiers that must make it
  reproducible across processes (e.g. `(seed, epoch, batch)`), drawn on CPU and moved to device
  when cross-device identity matters.
- **Bookkeeping never masks the run's error** (write reports in `finally`, catch only `OSError`
  there, warn).
- **Vectorize restarts** (a leading trial dim, `torch.func.vmap`) where the model allows; route to
  a plain-autograd path where it does not, gated centrally at one dispatch site, with the
  performance caveat documented.
- **Fairness components are shared code, not copied values** (§9.1).

---

## 8. Testing

### 8.1 Layout and style

- `pytest`, `tests/<feature>/` with its own `conftest.py` (adds the repo root to `sys.path`).
- Test modules open with a docstring mapping tests to spec IDs (`T1 … T4 of docs/FEATURE_x.md §6`).
- Test names carry the spec id: `test_t1_default_bit_identical`, `test_s3_rejects_rename`.
- Synthetic fixtures in `tmp_path` (a `synth.py` that builds fake run dirs/tensors); heavy external
  models (ASR, speaker/feature embedders, CLIP-like encoders) are mocked; an opt-in real test is
  marked and skipped by default.
- Parametrize over the registry so every model gets the same test.

### 8.2 The frozen-copy pattern (bit-identical defaults)

When a change touches a module whose default behaviour must not move:

1. Copy the pre-change module into `tests/<feature>/frozen_<module>_<githash>.py`.
2. Test that, at the same seed, old vs new have: the same `state_dict` keys and values, the same
   outputs, the same gradients, and the **same global RNG state afterwards** (construction consumed
   the same randomness).
3. Keep the frozen copy until the feature is superseded.

This is also the main tool for Phase-1 refactors of individual modules.

### 8.3 What to test

- Every gate: one passing and one failing case (the failing case asserts the message names the
  offenders).
- Every transform pair: round-trip identity at the lossless setting; sensible degradation below.
- Every disabled feature: structural no-op (§5.4).
- Safety rules of tools that touch existing outputs: originals are never created, edited, renamed
  or deleted, in production **or in tests** (write-gateway with an allow-list of tool-owned names).
- Math helpers (CIs, EER, aggregation) against hand-computed values.

---

## 9. Reproducibility and fairness

### 9.1 Fairness of comparisons

- When a new method is compared against a baseline, **every component common to both is held
  identical**: the victim, the matching objective, shared regularizer weights, preprocessing,
  decoders, targets, defence realization. Only the component under study differs.
- Components inherent to one method (its own pretrained generator, its iteration schedule) need not
  match, but are **stated**, not left implicit.
- Paired runs see the **byte-identical** transformed input where a transform is stochastic
  (dedicated, process-independent RNG for it).
- Off-by-default for confounds: a regularizer that could explain a gap between methods is an
  explicit experimental arm, off in the headline comparison.

### 9.2 Seeds and determinism

- One `experiment.seed` drives every RNG location (Python, NumPy, torch, CUDA, workers, init) via a
  single `set_random_seeds`; target choice is seeded separately at prep time (§4.4).
- Persist the resolved seed and the split identity (manifest hash) with the run.
- **A fixed seed does not make a GPU run bit-reproducible across sessions.** Write down, in
  `EXPERIMENTS.md`, what *is* reproducible (deterministic sub-paths, CPU) and what is not. Never
  attribute a small cross-run delta to a code change without re-running the baseline in the same
  session; report paired claims over the full target set.

### 9.3 "Before reporting anything" checklist (adapt per repo)

- `target_selection.json` diffed across branches that claim to be paired.
- Every gate printed PASSED; no downgraded-gate WARNING in the logs of a reported run.
- Ceilings (`upper_bound*` rows) reported next to the attack.
- Rank on the metrics that measure fidelity, not on ones known to be floor-limited (say which, and
  why, in `MAIN_CONTEXT.md`).
- Proportions with binomial CIs; continuous metrics with SD; state `n`.
- A defence/strength level is reported with its utility cost (paired accuracy at the same
  dimensionless knob).

---

## 10. Roadmap seed — items to carry into the target repo's `ROADMAP.md`

Add these as tracked items (Phase in brackets). Each becomes a feature doc when picked up.

**Structure and agnosticity**
- [P1] Config hierarchy with orthogonal groups; root config per entry point; per-corpus target configs.
- [P1] Victim registry + uniform interface (`forward`, `extract_embedding`, documented multimodal input structure); inferred dims.
- [P1] Modality-agnostic attack core on a single gradient currency; per-modality adapters for preprocessing, decoding, metrics.
- [P1] Run-folder naming, config snapshot, log tee, runtime report, `target_selection.json`.
- [P1] Unified metrics schema with `variant` column, `AVG` rows per variant, sentinel for N/A.
- [P1/P2] One definition per preprocessing transform per modality, sourced from the pretrained component's own processor.

**Verification gates**
- [P1 if passing, else P2] id-disjoint target gate (prep manifest + checkpoint sidecar, independently).
- [P1/P2] Checkpoint ↔ dataset pairing gate; `expect_*` config keys.
- [P1/P2] Victim-input representation gate per modality (normalized vs raw space, dtype, shape).
- [P1/P2] Model-mode consistency (true and dummy gradients from the same function).
- [P2] Pipeline round-trip check (rung 1) per modality; prior-capacity ceiling (rung 2) if a prior exists.
- [P2] `check_*_gates.py` for every cross-stage artifact (prepared targets, cached victims).

**Reproducibility and fairness**
- [P1] Single-seed wiring; independent RNG streams per concern; frozen, manifest-carrying target folders.
- [P2] Determinism audit: document what is and is not bit-reproducible.
- [P2] Fairness audit of every method comparison: shared components identical, inherent ones stated.

**Deferred (state, do not build)**
- Anything the survey flags as out of scope; each with a one-paragraph recipe so it is not re-derived.

---

## 11. Templates

### 11.1 `README.md`

```markdown
# <repo>

<One paragraph: what the project is (attack, modality, threat model) and its current objective.>

## What it does
<Two short paragraphs. Pointer: "See ROADMAP.md for status and MAIN_CONTEXT.md for the research context.">

## Environment
<Env tool + name; the one command to create and activate; where local dev runs; any platform gotcha.>

## Quick start
<3–6 copy-paste commands, one per headline run, each with a one-line comment.>

## Documentation map
| File | Purpose | Audience |
|---|---|---|
| `README.md` | What the repo is; quick start | Humans |
| `USAGE.md` | Commands, configs, models, metrics | Humans |
| `EXPERIMENTS.md` | The run grid and matrix | Humans |
| `MAIN_CONTEXT.md` | Research context and design (what/why) | LLMs + humans |
| `ROADMAP.md` | Status, implementation steps, bug ledger (how) | LLMs + humans |
`docs/` holds feature and hand-off docs; see `docs/README.md`.

## Datasets
| Config | Corpus | Modalities | Classes |

## Maintenance note
<The §2.4 protocol in four sentences.>
```

### 11.2 `MAIN_CONTEXT.md`

```markdown
# <Topic> — Knowledge Base

Conceptual context for <repo>. This document is the **what / why** — implementation-agnostic.
For the **how** (steps, config keys, file map) see `ROADMAP.md`; for running the code see `USAGE.md`.
Written to be usable by LLM agents and readable by humans. Read the Glossary first.

## What this repo is
## Glossary                       <- every term used later; one bullet each; "**Term:** definition."
## The approach
### <Baseline / problem formulation>   <- objective in a code block; what is shared with the comparison
### Current objective
### Validation ladder              <- rungs, what each isolates, the "attack cannot beat the ceiling" rule
### <Each design axis>             <- why it exists, the properties that make it a controlled experiment
## Design principles
### <Default threat model>
### <Preprocessing dictated by the pretrained component>
### <Normalization / padding / embedding levels — never conflated>
### <Split contract (id-disjoint), cross-repo if any>
### Preflight gates over post-hoc checking
### Reproducibility
### Metrics hygiene
## Victim model zoo                <- interface, why architectural choices matter for invertibility
## Evaluation metrics (conceptual) <- axis per metric; which ones rank fidelity and which are floors
## Novelty threads                 <- N1..Nk; which is in scope now
## Where the detail lives          <- Need -> docs/ file
```

### 11.3 `ROADMAP.md`

```markdown
# <repo> Roadmap
This file is the persistent project context for humans and LLM agents: done / in progress / future.
Update it at the end of each implementation day.

## Project end goal
## Current objective (narrowed scope)
<Building blocks (locked). Explicitly out of scope (deferred). Reproducibility (locked).>

## Status snapshot
### Completed
- **<Item> (YYYY-MM-DD)** — <what changed>. *Symptom:* <what was observed>. *Cause:* <measured root
  cause, with the script that measured it>. *Fix:* <what was done, file::function>. *Effect:*
  <before → after numbers on <target set>>. <What it does NOT change.> Applies to new runs only;
  older outputs keep the old numbers.
### In progress
### Phase-2 bug ledger
| id | symptom | evidence (file:line, run) | suspected cause | affects | status |

## Implementation reference — <current objective>
### Step 1 — <...>               <- ordered steps with the locked technical details

## Deferred / future work        <- each with a one-paragraph recipe

## Standard output layout        <- per run type: the tree of §4.2

## Daily update protocol (required)
1. Completed today  2. Open issues  3. Next-day first tasks (3–5, ordered)
4. Command(s) that currently work + expected behaviour  5. Config/schema changes (added/renamed keys)
```

### 11.4 `USAGE.md`

```markdown
# Usage Guide — <repo>
Practical reference: commands, configs, model registry, metrics. No implementation details (ROADMAP.md);
no research context (MAIN_CONTEXT.md).
> **Environment.** <one line>

## 1. Common runs              <- per headline experiment: a commented, numbered bash block (0. prep, 1. rung 1, 2. ...)
### Preflight gates           <- what each gate prints, how to read a WARNING
## 2. Switching the victim model   <- registry table: name | config | family | input | notes
## 3. Loading trained weights
## 4. Key configs             <- hierarchy order; one table per subsystem: Path | Default | Notes
### Available presets         <- Config | Script | Description
## 5. Evaluation metrics      <- Metric | Column | Axis; then output files per run: File | Location | Content
## 6. Data format
## 7. Where the rest lives    <- Need -> Doc
```

### 11.5 `EXPERIMENTS.md`

```markdown
# Experiments — <repo>
The run matrix and copy-paste commands. How: USAGE.md. Why: MAIN_CONTEXT.md.

## 1. The grid
| Group | Choices | What it decides |
### Combinations that are hard errors, by design
### Run-folder names
## 2. Prep once (do this first)
## 3. The run matrix
### A — Ceilings. Run these before any attack.
### B — <...>
## 4. Minimum publishable set
## 5. Before reporting anything
```

### 11.6 Feature doc — `docs/FEATURE_<name>.md`

```markdown
# Feature: <name> (<one-line scope>)

Status: DRAFT v0.1 (YYYY-MM-DD) · Owner: <owner> · Phase: <2|3>
Workflow: **two-phase**. Phase 1 = investigate + report, no code changes. Phase 2 = implement only
after explicit confirmation.
Environment: <env activation line>.

## 0. Goal                         <- the question it answers / the defect it fixes, and why it matters for a number
### 0.1 Instructions for the implementing agent
- Read first: CLAUDE.md, the core docs, <related docs>, this doc.
- Native decisions allowed (layout, names, reuse); **list every deviation in the Phase 1 report**.
- Non-negotiable: <frozen contracts>, additive-only schema, no deletion of outputs.
- End of Phase 2: update <which core docs, which sections>.

## 1. Background: what already exists (keep, do not revert)
## 2. Locked decisions             <- numbered; each with its reason
> OWNER: <a decision still to confirm, with the recommended default>
### Config schema                  <- yaml block with inline comments, defaults = old behaviour
### Semantics                      <- per mode/value
## 3. Design / reference implementation
## 4. Files                        <- file -> change
## 5. Phase 1 checklist (report, do not implement yet)
1. Locate <x>; confirm <assumption>. Report the exact site. Do not assume; verify.
...
Then confirm → Phase 2.
## 6. Validation                   <- back-compat (bit-identical defaults), correctness gates, wiring, tests T1..Tn
## 7. Future (not in scope; add to ROADMAP.md)
## 8. As implemented (vX, YYYY-MM-DD): deviations from this doc
### 8.1 File map                   <- Piece | Where
### 8.2 Where the doc was wrong or incomplete   <- Doc said | Shipped | Why (with measurements)
```

### 11.7 `CLAUDE.md` for the target repo

```markdown
# CLAUDE.md

Read MAIN_CONTEXT.md. During the practices migration also read docs/REPO_PRACTICES_TRANSFER.md.

## Environment
- Always run inside the `<env>` environment: `<activation command>`. This applies to every feature
  (attack, training, tools, tests). <Where local dev runs; platform gotchas, e.g. which side runs git.>

## Workflow
- Two-phase per change: report (no code changes) → apply after explicit confirmation.
- Current migration phase: <0|1|2|3>. In Phase 1, outputs must stay identical to the golden baseline;
  bugs go to the ROADMAP ledger, not into the code.
- Surface conflicts with the docs; do not work around them.
- No commits until reviewed.

## Deleting files and outputs
- Never delete compute-intensive outputs (checkpoints, run dirs, golden baselines, caches, long logs)
  without asking first — including ones the agent generated.
- No recursive deletes with wildcards; delete exact paths only, after checking them.
- If unsure what a deletion or other irreversible command (`git clean`, `git reset --hard`,
  `git checkout -- .`, overwriting results) would remove, ask first.
```

### 11.8 Equivalence checker output (Phase 1)

```
[equiv] golden=golden/<run>  new=outputs/<run>
[PASS] config      resolved values identical (after rename map: 3 keys)
[PASS] rng         state hash after model build / after attack identical
[PASS] g_true      42/42 tensors sha256-identical
[PASS] init        4 trials x 2 targets identical
[PASS] loss        2000 steps, max|Δ| = 0.0
[PASS] recon       max|Δ| = 0.0
[PASS] metrics     sample_metrics: 16 rows x 14 cols identical
RESULT: IDENTICAL (7/7)          # exit 0; any FAIL -> exit 1 with the first differing step/tensor
```

### 11.9 Gate function skeleton

```python
def assert_<claim>(<inputs>, source: str) -> list[str]:
    """Fail loudly unless <claim>.

    <Which result is invalid if this is violated, and why the run would otherwise look fine.>
    Returns <evidence> on success so the caller can print it.
    """
    offenders = [...]
    if offenders:
        raise RuntimeError(
            f"<CLAIM> FAILED — {len(offenders)} <thing>(s) {offenders[:20]} <violate what> per {source}. "
            "<What this invalidates>. <Exact remediation command or flag>."
        )
    return evidence

# call site
try:
    ev = assert_<claim>(..., source="<record name + identifying fields>")
    print(f"[gate] <claim> PASSED — {len(ev)} <thing>(s) {ev[:10]}{' ...' if len(ev) > 10 else ''}")
except RuntimeError as exc:
    if hard:            # cfg.<subsystem>.assert_<claim>, default true
        raise
    print(f"[gate] WARNING: <claim> check FAILED but was downgraded by <flag>. "
          f"This run reports NO <claim> number.\n{exc}")
```

---

## 12. Working protocol for LLM agents

### 12.1 Start of session

Read `CLAUDE.md`, then `MAIN_CONTEXT.md`, `ROADMAP.md` (status + ledger), and the feature doc for
the task. Read `USAGE.md` / `EXPERIMENTS.md` when a command, config or run is involved. Check which
migration phase the repo is in (`CLAUDE.md`) and apply that phase's allowed/forbidden list (§1).

### 12.2 Every change: report → apply

1. **Report (no code changes):** locate every site involved and verify each assumption in the
   doc against the code (do not assume); list call sites a generalization must cover; propose the
   design; list every deviation from the doc ("native decisions") with reasons; surface conflicts
   between docs and code. Stop for confirmation.
2. **Apply:** implement; add tests; run the relevant gates/equivalence checks; update the docs that
   own the change (§2.4); write the "As implemented" section of the feature doc.

### 12.3 Judgement rules

- **Surface conflicts; don't work around them.** If the code contradicts a doc, or two docs
  contradict each other, say so and ask — never silently pick one.
- **Correctness over instrumentation** (§0.2). In an audit, a "faithful-to-the-reference but
  surprising" behaviour gets one line, not a proposed change.
- **Measure before claiming.** Any statement about cause or effect in a report or doc carries the
  command/script and the number.
- **Frozen contracts** (preprocessing config, splits, checkpoint sidecars, label maps) never change
  silently; a change to one is its own reviewed decision.
- **Schema changes are additive.**
- **Never delete outputs** without asking (§11.7).
- **Commits:** short imperative subject (`Fix config mismatch`, `Add <feature> support`); a spec
  lands as `Spec <feature>` before `Impl <feature>`; Phase-1 commits record the golden check in the
  body; one bug per Phase-2 commit.

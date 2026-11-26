# CLAUDE.md

Read `MAIN_CONTEXT.md`, then `ROADMAP.md` (status + bug ledger). During the practices migration also
read `docs/REPO_PRACTICES_TRANSFER.md` (the plan), `docs/PHASE0_SURVEY.md` (evidence per bug) and
`docs/PHASE1_REFACTOR_PLAN.md` (current phase).
The paper draft this code supports is `docs/main.tex` (CXGIA: cross-modal prior-guided gradient
inversion on FedCola).

## Environment
- **Always run inside WSL (Ubuntu) on this machine, in the `censor` conda env.** This applies to every
  feature: attack runs, data prep, tools, tests. Never use native-Windows Python for this repo.
  - Repo path inside WSL: `/mnt/d/repos/censor`
  - Interpreter: `~/miniconda3/envs/censor/bin/python` (or `conda activate censor` in a login shell)
  - Example: `wsl -e bash -lc "cd /mnt/d/repos/censor && ~/miniconda3/envs/censor/bin/python -m pytest tests"`
- Local GPU: RTX 5070 Ti Laptop (sm_120, 12 GB) → needs the env's torch 2.11 nightly cu128.
- Remote experiments will run on AWS g6.xlarge (1× NVIDIA L4, 24 GB). Code and configs must not hardcode
  local paths, the local GPU, or `/home/ubuntu/mnt-disk/...`; use config/env roots.
- Git is run from the Windows side (Git Bash); Python only from WSL.

## Workflow
- Two-phase per change: **report** (no code changes) → **apply** only after explicit confirmation.
- Current migration phase: **Phase 0 complete (2026-11-26); Phase 1 in progress — steps 1–6 done, next is
  step 7 (clean config groups + paper presets), see `docs/PHASE1_REFACTOR_PLAN.md` §3 and §6.** Phase 1 = behaviour-preserving refactor: every Phase-1 commit must pass
  `python scripts/verify_refactor_equivalence.py golden <new_capture>` with `RESULT: IDENTICAL`; bugs go to
  the ledger in `ROADMAP.md` (evidence in `docs/PHASE0_SURVEY.md`), never silently into the code.
- Owner decision D4: legacy code outside the paper path (CENSOR defences, `run_rec.py`, GGL/GIAS/Yin/
  StyleGAN2/FedAvg, `dnnlib/`, `torch_utils/`, the `run-*.sh` wrappers, the flat YAMLs) stays untouched —
  note issues, do not move, delete or refactor it.
- `golden/` is the reference baseline: never overwrite or delete it; capture new runs into another dir.
- Do not assume. Verify every claim about the code with a measurement or a file:line, and raise
  conflicts between code, configs and the paper instead of working around them.
- No commits until reviewed.

## Deleting files and outputs
- Never delete compute-intensive outputs (checkpoints, run dirs, golden baselines, caches, long logs,
  `~/mnt-disk/results/**`) without asking first — including ones the agent generated.
- No recursive deletes with wildcards; delete exact paths only, after checking them.
- If unsure what a deletion or other irreversible command (`git clean`, `git reset --hard`,
  `git checkout -- .`, overwriting results) would remove, ask first.

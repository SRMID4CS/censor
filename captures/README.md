# captures/ — verification captures (gitignored except this file)

Every behaviour-preserving change is proved by re-capturing the golden set and comparing it with the reference:

```bash
# WSL, censor env
python scripts/capture_golden.py --out captures/phase1/<step>_legacy --via legacy
python scripts/capture_golden.py --out captures/phase1/<step>_hydra  --via run_attack
python scripts/verify_refactor_equivalence.py golden captures/phase1/<step>_legacy > captures/phase1/<step>_legacy/EQUIV_REPORT.txt
```

- `../golden/` is the **reference baseline** (Phase 0, commit 528f595). It stays at the repo root because tests
  (`tests/config/test_adapter_equality.py`) and the golden presets (`golden/fixtures/data/`) read it. Never overwrite or
  delete it.
- This folder holds the proofs only. Layout: `captures/<phase>/<step>_<entry>/`, where `<entry>` is `legacy` (the
  legacy shim scripts `run_joint_mm_rec.py` / `run_mm_rec.py`) or `hydra` (`scripts/run_attack.py`). Each holds the 10 golden
  runs and its `EQUIV_REPORT.txt`. A capture of about 95 MB is cheap to recreate from its commit, so the owner may delete
  old ones (ask before an agent does).

| Folder | What it proves |
|---|---|
| `phase0/attempt1_invalid`, `phase0/attempt1_invalid_rerun` | first golden attempt: found B31, B32 and the Flickr fixture size; invalid as a baseline |
| `phase0/noise_floor` | re-capture of the unchanged code = IDENTICAL 10/10 (the comparison is exact) |
| `phase1/step3_*` … `phase1/step7_hydra` | each Phase-1 step / commit IDENTICAL 10/10 (see `docs/PHASE1_REFACTOR_PLAN.md` §6) |
| `phase2/b35_hydra` | B35 fix: every check identical except the `target_id` column of 134 result tables, which now equals `target_selection.json` (verifier says DIFFERENT 9/10 by design) |
| `smoke/` | short GPU runs (env / data / id checks); not proofs |

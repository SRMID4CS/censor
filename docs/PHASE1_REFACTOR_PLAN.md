# Phase 1 — behaviour-preserving refactor plan

Status: **DRAFT v0.1 (2026-11-26)** · Owner: repo owner · Phase: 1 of `docs/REPO_PRACTICES_TRANSFER.md`
Workflow: **two-phase**. This document is the report; nothing in it is implemented until confirmed.
Environment: WSL Ubuntu, `censor` conda env.

## 0. Goal

Bring the paper's code path up to §2–§9 of the transfer doc — one hierarchical config, one thin entry point,
a victim registry, inferred dimensions, preflight gates, additive run records, tests — **with every golden
run byte-identical** to its capture in `golden/` (`scripts/verify_refactor_equivalence.py` →
`RESULT: IDENTICAL`). Every hardcoded embedding dim, sequence length, patch size, generator dimension and
DCBA list becomes config-level or inferred **only where the inferred value is provably equal to today's**;
where it is not (B08 ResNet patch size, B02 normalisation, B26 head size, B12 image-norm divisor) the old
value stays and the difference stays in the ledger for Phase 2.

### 0.1 Constraints
- Scope = the paper path: `run_joint_mm_rec.py`, `run_mm_rec.py` (unimodal clients),
  `MultimodalJointGradientReconstructor` and the `GradientReconstructor` methods it uses, FedCola victims,
  CIFAR-100-MM / COCO / Flickr30k loading, gradient subsets, text utils, metrics.
- **Untouched (owner D4):** CENSOR defences, `run_rec.py`, GGL / GIAS / Yin / CMA-ES / StyleGAN2 / FedAvg
  paths, `dnnlib/`, `torch_utils/`, `inversefed/genmodels/`, the 31 `run-*.sh`, the 24 flat YAMLs, the
  root legacy notes. They keep working exactly as now; nothing is moved or deleted.
- Forbidden in Phase 1 (transfer doc §1.2): any change of default, formula, weight, preprocessing,
  RNG consumption order, parameter registration order, float-op order in the objective, or existing output
  schema; any bug fix.

## 1. Design

### 1.1 Config tree (Hydra 1.3 + OmegaConf 2.3, installed)

```
configs/
  default_attack.yaml          # root: axes, choices, one example command in the header
  paths/      local_wsl.yaml  aws_g6.yaml                 # data_root, output_root, cache roots (no hardcoded /home/ubuntu)
  model/      fedcola_d6.yaml fedcola_d12.yaml fedcola_d2.yaml resnet18_small.yaml resnet18_full.yaml …
              # model.architecture = registry key, model.pretrained, model.dropout, FedCola sharing flags
  targets/    cifar100_mm_10.yaml coco_10.yaml flickr30k_10.yaml cifar100_img_10.yaml coco_img_10.yaml … + *_smoke
              # pins dataset key, client type, seq_len, target ids (target_id, increment, num_exp), corpus root
  attack/     ig.yaml mmgia.yaml gifd.yaml gifd_mmgia.yaml cwf.yaml cxgia.yaml ig_img.yaml gifd_img.yaml
              # algorithm switches, budgets, regulariser weights, CLIP block, GIFD block incl. dcba
  experiment/ golden_<run>.yaml            # one preset per golden run (not a grid point: budgets shrunk)
```

Defaults order: `_self_`, `paths`, `model`, `targets`, `attack` (attack last so it can override shared
budgets). Run name `outputs/<attack>_<dataset>_<abbr-values>_<YYYYmmdd_HHMMSS>_<githash>/` via
`experiment.naming_keys`.

**DCBA becomes three keys** (`attack.gifd.dcba: {mode: gaussian, total: 13000, peak_layer: 7, sigma: 5}`;
`mode: uniform` → `[total/L]*L`; `mode: explicit` → `steps:` list kept for old runs). Measured: all 15
committed lists regenerate exactly from Eq. (dcba-exp); a test pins this.

### 1.2 Compatibility adapter — the key to bit-identity

`src/config/legacy.py::to_legacy(cfg) -> (flat_config: dict, argv: list[str])` produces **exactly** the
flat YAML dict and the FedCola CLI that `run_joint_mm_rec.py` / `run_mm_rec.py` consume today. The new
entry calls the same pipeline with that pair. Two properties are tested, not assumed:
1. For every golden run, composing `experiment=golden_<run>` and applying `to_legacy` yields a dict equal
   to `golden/<run>/config.yml` (minus `output_dir`) and the same argv.
2. Running that experiment through the new entry → verifier `IDENTICAL`.

Later Phase-1 steps then move logic out of the shim one piece at a time, always re-running the verifier.

### 1.3 One pipeline, two thin shims

The `__main__` body of `run_joint_mm_rec.py` moves **verbatim** into `src/pipeline/attack_run.py`
(`setup → load targets → true gradient → reconstructor config → reconstruct → evaluate → write`). Where the
two entry scripts differ, both behaviours stay behind one explicit mode (transfer doc §1.2):

| Difference | `run_joint_mm_rec.py` | `run_mm_rec.py` | Mode key |
|---|---|---|---|
| true gradient | `allow_unused=True`, `None → 0` | plain `autograd.grad` | `pipeline.true_grad`: `zero_fill` or `strict` |
| gradient norm | over non-zero tensors | over all tensors | same key |
| reconstructor | `MultimodalJointGradientReconstructor` for `optim: joint` | `GradientReconstructor` | `attack.optim` |
| labels passed | `None` | `None` for IMG_TXT else labels | follows `model` |

`run_joint_mm_rec.py` and `run_mm_rec.py` become ~20-line shims (argparse + YAML → same pipeline) so every
`run-*.sh` keeps working unchanged. New entry: `scripts/run_attack.py` (Hydra). `> OWNER P1-D1`.

### 1.4 Registry and inferred values (each with an equality gate against the legacy rule)

| Value | Resolver | Phase-1 behaviour |
|---|---|---|
| victim | `src/models/registry.py`: name → existing `mome_*` builder (unchanged, via timm) | dispatch only; same constructor call |
| text dummy shape | `resolve_txt_shape(model, seq_len)` = `(seq_len, model.embed_dim)` | assert == legacy `(10 or 20, 384)`; gate: `seq_len == text position-table rows` |
| patch size | `resolve_patch_size(model)` = `embeddings[0].embed.patch_size` for ViT | ViT: assert == legacy substring rule. ResNet: return the **legacy** value (8 / 16) and print a WARNING that the patch prior is applied to a non-patch victim (B08 stays open) |
| BigGAN z-dim, classes, layer count | `G.config.z_dim`, `G.config.num_classes`, `len(G.generator.layers)` | assert == 128 / 1000 / 13; validate `steps`, `lr_io`, `max_radius_*` lengths == layer count |
| image size | `model.embeddings[0]` img size | assert == GT tensor size |
| `num_images` | validated | `ValueError` for `> 1` with CLIP terms (passes on all current configs) |
| BERT `[CLS]/[SEP]` ids | `tokenizer.cls_token_id / sep_token_id` | assert == 101 / 102 |
| paths | `paths/*.yaml` | replaces `/home/ubuntu/mnt-disk/...` and relative `N/A` in new configs only |

Normalisation (B02), `num_classes` (B26), `image_norm` divisor (B12) are **not** inferred in Phase 1.

### 1.5 Preflight gates (all must PASS on current behaviour)

`[gate] text-length`, `[gate] subset-non-empty` (img / txt subsets select ≥ 1 parameter),
`[gate] batch-size-1`, `[gate] generator-geometry`, `[gate] victim-input-size`. A gate that would fail on
current behaviour has found a bug: it goes to the ledger and ships in Phase 2.

### 1.6 Additive run records (no existing file changes)

`config.yaml` + `config.txt` (resolved Hydra), `legacy_config.yml` (what the pipeline consumed),
`runtime_report.json` (written in `finally`), `target_selection.json` (attacked ids in order). Existing CSVs,
PNGs and folder tree inside the run directory unchanged.

### 1.7 Reconstructor module split (later Phase-1 step) `> OWNER P1-D2`

`inversefed/reconstruction_algorithms.py` (2833 lines) → `src/attack/{closure.py, cross_modal.py,
confidence.py, gifd.py, joint.py, costs.py, priors.py}` by **verbatim moves** of the methods the paper path
uses; the untouched legacy methods stay in the old file, which re-exports the moved names so every legacy
import still resolves. Each move is one commit + verifier + a frozen-copy test (§8.2 of the transfer doc).

### 1.8 Findings from the golden capture that shape Phase 1

- **B32 (seedless GAN-free victims).** Phase 1 keeps `set_seed: null` reachable and bit-identical (the golden
  harness pins the global numpy RNG to make it testable). New Hydra presets should not *silently* inherit it:
  `attack=ig`/`mmgia` will carry `experiment.seed: null` with a loud `[preflight] WARNING: victim seed drawn
  from the unseeded global RNG — this run is not paired with any seeded run` line; making the seed explicit is
  a Phase-2 decision (`> OWNER`, ledger B32).
- **B31 (stale unimodal configs).** The Hydra presets for unimodal clients are written complete; the legacy
  YAMLs stay untouched (D4) and keep crashing until the owner decides otherwise.

## 2. Locked decisions

1. Bit-identity against `golden/` (CPU, determinism forced) is the only acceptance criterion for a Phase-1
   commit; the commit body records `golden: N/N identical`.
2. Legacy entry points keep their CLI and YAML format.
3. `hydra-core==1.3.2`, `omegaconf==2.3.0`.

> OWNER P1-D1: make `run_joint_mm_rec.py` / `run_mm_rec.py` thin shims over the shared pipeline
> (recommended — one definition of the run loop) **or** leave them as duplicated, untouched scripts and
> have only the new entry use the pipeline.

> OWNER P1-D2: include the reconstructor module split (§1.7) in Phase 1 (recommended, after steps 1–5 are
> green) or defer it to after Phase 2.

## 3. Steps (each = one commit, verifier IDENTICAL before the next)

1. `configs/` tree + `src/config/{compose,legacy,validate,dcba}.py` + tests (adapter equality on all golden
   presets; DCBA regeneration; validation rejects unknown keys).
2. `src/pipeline/attack_run.py` (verbatim move) + `scripts/run_attack.py` + golden presets; capture through
   the new entry → IDENTICAL.
3. Shims for the two legacy entry scripts (if P1-D1 = shims) → IDENTICAL through the old entries too.
4. Resolvers + gates (§1.4, §1.5) wired into the pipeline, with legacy-equality assertions → IDENTICAL.
5. Additive run records (§1.6) → IDENTICAL (verifier ignores the new files).
6. (P1-D2) reconstructor split, one module per commit → IDENTICAL each.
7. Docs: `USAGE.md`, `EXPERIMENTS.md`, `ROADMAP.md` updated; this doc gets "As implemented".

## 4. Validation

Golden verifier on all 10 runs after every step; `pytest tests/` green; noise floor re-measured if the
environment changes. Tests T1 DCBA regeneration, T2 adapter equality per preset, T3 resolver equality per
registered victim, T4 each gate pass + fail case (fail message names the offender), T5 `to_legacy` rejects
unknown keys.

## 5. Future (not in scope; already in `ROADMAP.md`)

Ceiling rungs, unified metrics schema with `variant`, every ledger fix.

## 6. As implemented (steps 1–3, 2026-11-26): deviations from this doc

### 6.1 File map

| Piece | Where |
|---|---|
| Hydra tree | `configs/default_attack.yaml`, `configs/paths/{local_wsl,aws_g6}.yaml`, `configs/experiment/{_none,golden_G1..G10}.yaml` |
| Compose / adapter / DCBA / validation | `src/config/{compose,legacy,dcba,validate}.py` |
| Shared run loop | `src/pipeline/attack_run.py` (generated; see its docstring) |
| Hydra → run loop | `src/pipeline/hydra_run.py::run_flat`, `scripts/run_attack.py` |
| Legacy entries | `run_joint_mm_rec.py`, `run_mm_rec.py` (shims, `main(variant=...)`) |
| Tests | `tests/config/test_dcba.py` (T1), `test_adapter_equality.py` (T2), `test_validate.py` (T5) |
| Capture via Hydra | `scripts/capture_golden.py --via run_attack` |

### 6.2 Where the doc was wrong or incomplete

| Doc said | Shipped | Why |
|---|---|---|
| §1.1: groups `model/`, `targets/`, `attack/` with nested keys | Composed keys stay **flat**; groups so far are `paths/` + `experiment/` presets. Values come from the committed YAML named by `legacy_base`, overlaid with `override:` deltas | Byte-identity of the config dict requires reproducing behaviourally irrelevant per-file quirks (e.g. `defense_setting` is `null` in some YAMLs and the string `"None"` in others, B29). Re-typing 70 keys per base into nested groups was the main risk; the floor + delta design makes T2 pass by construction. Value migration into clean `model/targets/attack` groups is a later Phase-1 step, each re-proven by T2 |
| §1.2: `to_legacy` adapter | As planned, plus `override.dcba` → `steps` and `override._add_<key>` for keys a stale floor lacks (B31); an unknown `override` key raises | Keeps every B31 completion explicit and visible |
| §1.4: validation of required keys per path | `validate_legacy_cfg` checks only a known `optim` and **non-empty `steps`/`lr_io` for GAN-based runs** | The legacy reconstructor backfills every `DEFAULT_CONFIG` key (`num_sample`, …), so requiring them rejected configs the code accepts (found when G6 failed validation). Empty `steps` is the one backfill that silently runs zero GIFD iterations |
| §1.3: "verbatim move" of the body | Done by a **generator** (one-off script, not kept) that copies the source lines and applies six exact single-match edits; it aborts if an edit matches 0 or >1 times | Hand-copying ~720 lines is where a silent edit would slip in |
| §1.3: mode key `pipeline.true_grad` | One `variant: joint` or `mm` covering all six differences; selected by `_meta.variant` | The six differences always travel together (they are the two scripts) |
| `experiment=` selection | `experiment` is a defaults-list group (`_none` default), so `experiment=golden_G1` works without `+` | Usability; ordering `_self_ → paths → experiment` so a preset overrides the base |

### 6.3 Proof

T2 (config + argv identity) for all 10 golden runs; full captures `captures/phase1/step3_legacy/` (shims) and
`captures/phase1/step3_hydra/` (`run_attack.py`) both verify `RESULT: IDENTICAL (10/10 runs)` against `golden/`.

### 6.4 Step 4 (resolvers + gates)

| Doc said (§1.4–1.5) | Shipped | Why |
|---|---|---|
| Resolvers "assert == legacy" | On equality the victim's value is used; on mismatch the **legacy value is kept** and a WARNING names B24/B08 (no raise) | Raising would change the behaviour of a currently running (silently wrong) config, which Phase 1 forbids; the hard gate is the Phase-2 fix |
| BigGAN z-dim / classes / layer count resolved from the generator | Asserted by the `generator-geometry` gate against the literals in the reconstructor; the literals themselves move in step 6 (they live in `reconstruction_algorithms.py`) | Keeps step 4 out of the reconstructor; the gate proves the literals equal the artifact today |
| `[gate] text-length` = seq_len vs position table | Folded into `resolve_txt_shape`: checks dummy shape = `(seq_len, embed_dim)` **and** position rows = seq_len | The position table is built from `seq_len`, so the meaningful mismatch is the legacy dummy shape |
| BERT `[CLS]/[SEP]` ids from the tokenizer | Not done in step 4 | They live in `utils/text_utils.py`, called from inside the reconstructor; moves with step 6 |
| Subset gate on all subset keys | Only the keys the run actually uses (`img_indices`/`txt_indices` for the joint reconstructor, `indices` otherwise) | An unused key with an empty selection is harmless and must not fail a valid run |

Proof: `captures/phase1/step4_legacy/` and `captures/phase1/step4_hydra/` both `RESULT: IDENTICAL (10/10 runs)`.

### 6.5 Step 5 (additive run records)

| Doc said (§1.6) | Shipped | Why |
|---|---|---|
| `config.yaml` + `config.txt` (resolved Hydra) | `config.yaml` = `OmegaConf.to_yaml(cfg, resolve=True)`; `config.txt` = the reproducing `python scripts/run_attack.py …` line + one override per line. Hydra entry only | The legacy entries have no Hydra config; inventing one would be a claim the run did not make |
| `legacy_config.yml` | Byte copy (`shutil.copyfile`) of the `--config` file | `experiment_config_<ts>.yml` already exists but is a re-dump (key order / formatting differ); a byte copy is exact |
| — | `cli_args.json` (added) | Many run settings are CLI flags (`--model_name`, `--seq_len`, `--modalities`, …), not YAML keys; without it a run is not reconstructible |
| `target_selection.json` (ids in order) | `{epoch, exp_index, target_ids}` per selection, rewritten after each one | Survives a run killed without unwinding (SIGKILL / OOM), where `finally` does not run |
| `runtime_report.json` in `finally` | `run()` = `try: _run() / finally: records.finish(err)`; the run's exception propagates unchanged (verifier `status` check) | Includes `model_seed`: for GAN-free configs (B32) this is the only record of which victim was attacked besides the CSV `seed` column |

Where the records are written: the run root `<output_dir>/<exp_name>/` (captured before the epoch loop
reassigns `save_dir`). The verifier compares only files that exist in `golden/` (PNG/TXT) plus CSVs, so the new
JSON/YAML files are invisible to it by construction; none of them is a CSV.

Proof: `golden: 10/10 identical` via the legacy shims (`captures/phase1/step5_legacy/`) and `10/10` via `run_attack.py` (`captures/phase1/step5_hydra/`); every run root holds the new files (4 legacy, 6 Hydra), G10 records `status: error, UnboundLocalError` (B18) in `runtime_report.json`, GAN-free runs record `set_seed: null` with the drawn `model_seed`.

### 6.6 Step 6 (reconstructor split, P1-D2) and 6h (literals read from the artifacts)

Paper-path methods moved **verbatim** (cut by AST position, pasted unchanged) into mixin classes that
`GradientReconstructor` (GR) / `MultimodalJointGradientReconstructor` (MJ) inherit; `inversefed/reconstruction_algorithms.py`
(2833 → 1357 lines) re-exports every moved name, so `inversefed.GradientReconstructor`, `run_rec.py` and the capture
hooks (`setattr(GR, …)`) are unchanged. Old line numbers below are those of tag `tdsc-before-refactor-v1` (528f595) —
the `:NNNN` evidence in the ROADMAP ledger uses them.

| Module | Contents (old lines) | Commit |
|---|---|---|
| `src/attack/costs.py` | `reconstruction_costs` (2687–2808) | 6a |
| `src/attack/priors.py` | `patch_prior_loss` (2811–2833) | 6b |
| `src/attack/confidence.py` | `ConfidenceFusionMixin`: `compute_quality`, `compute_confidence`, `compute_fused_embedding` (1808–1876) | 6c |
| `src/attack/cross_modal.py` | `CrossModalMixin`: `extract_text_between_tags`, `clip_similarity`, `compute_clip_embeddings` (1738–1806, 1878–1902) | 6d |
| `src/attack/constants.py` | `imsize_dict`, `save_interval` (38–48) | 6e |
| `src/attack/closure.py` | `ClosureMixin`: `_init_text_embeds`, `_init_images`, `_gradient_closure`, `_score_trial` (1368–1724) | 6e |
| `src/attack/gifd.py` | `SphericalOptimizer` (142–152); `GIFDMixin`: `init_dummy_z`, `gen_dummy_data`, `count_trainable_params`, `init_var`, GR `invert_biggan`, `inter_optimizer`, `choose_optimal`, `get_lr` (372–976, 1726–1730) | 6f |
| `src/attack/joint.py` | `JointMixin`: MJ `reconstruct`, `joint_inter_optimizer`, `invert_biggan`, `joint_reconstructor` (1921–2185, 2344–2519) | 6g |

Bases: `GR(ConfidenceFusionMixin, CrossModalMixin, ClosureMixin, GIFDMixin)`; `MJ(JointMixin, GR)` — `JointMixin`
first, so MJ's `reconstruct` / `invert_biggan` override GR's exactly as when they were in the class body.

| Doc said (§1.7) | Shipped | Why |
|---|---|---|
| Modules `closure, cross_modal, confidence, gifd, joint, costs, priors` | Those + `constants.py` | A mixin importing `imsize_dict` / `save_interval` back from `reconstruction_algorithms` is an import cycle (that module imports the mixins at its top) |
| "Methods the paper path uses" | Moved: everything above. **Stayed** (legacy-mixed, D4): GR `__init__`, `reconstruct` (GGL/GIAS/StyleGAN dispatch), `reconstruct_by_latentCode` (nevergrad/GGL branches; also the GAN-free `mm` path), `gias_param_search`, `invert_stylegan2` (GR and MJ), `set_initial_z`, `infer_label`; `FedAvgReconstructor`, `loss_steps`, `BNStatisticsHook`, `MappingProxy`, `DEFAULT_CONFIG` | Splitting legacy branches out of a method is not a verbatim move |
| Frozen copy: same `state_dict` / outputs / gradients / RNG | `tests/attack/frozen_reconstruction_algorithms_528f595.py` (byte-identical blob `658426a8`) + T7: (a) every `(class, method)` resolves through the live MRO to an AST-identical definition; (b) method sets unchanged; (c) top-level functions / class bodies identical, constants equal; (d) every moved definition binds each global it reads to the **same object** as the old module (mutation-checked: deleting one import fails it); (e) frozen vs live outputs + global RNG state bit-identical for the pure pieces | The reconstructor holds no weights of its own; AST + binding identity proves the move, golden proves the whole run |
| Verifier per commit | Legacy entry on every commit (6a–6h); both entries on 6g and 6h | The Hydra entry differs only before the run loop (proved 10/10 at steps 3–5); the code under the split is shared |
| — | `src/attack/__init__.py` imports `inversefed` first | Makes `import src.attack.<module>` safe as a first import (otherwise `inversefed` → `reconstruction_algorithms` → half-initialised mixin module) |

**6h — literals read from the artifacts (the only non-verbatim edits; T7 checks the frozen source with exactly these
substitutions applied):** `init_dummy_z` draws `torch.randn(n, G.config.z_dim)` (was 128); `init_var` uses
`self.G.config.num_classes` (was 1000, three sites); `utils/text_utils.py` takes `[CLS]`/`[SEP]` from
`tokenizer.cls_token_id` / `sep_token_id` (was 101/102; B17) and both `get_true_length` callers pass
`data_holder.get('bert_tokenizer')`; the bert-base-uncased fallback ids remain as named constants for tokenizer-less
calls. The `generator-geometry` gate now checks `z_dim` / `num_classes` are positive ints instead of pinning 128 / 1000
(per-layer list checks unchanged). Equal on every current run: BigGAN-deep-256 has 128 / 1000 (gate evidence in every
`main.log`) and the cached bert-base-uncased tokenizer has 101 / 102 (test `test_t7e_bert_base_uncased_ids_are_the_old_literals`).

Observation (not a bug): every committed config uses `cost_fn: sim_cmpr0`; with ratio 0 the top-k mask keeps every
entry, so it equals the cosine cost `sim` the paper describes. Two dead/odd branches of `reconstruction_costs` are
ledgered as B34.

Proof: `golden: 10/10 identical` on every commit 6a–6h via the legacy shims (`captures/phase1/step6{a..h}_legacy/`) and `10/10` via `run_attack.py` after 6g and 6h (`captures/phase1/step6g_hydra/`, `captures/phase1/step6h_hydra/`)

### 6.7 Step 7 (clean groups, no value floor)

The committed flat YAMLs are no longer read by the Hydra entry (`legacy_base` is refused with a pointer to the shims).
Groups carry the legacy key names under `<group>.flat` — renaming keys would be a behaviour risk with no Phase-1 gain —
and `src/config/legacy.py` merges them with **one owner group per key** and per FedCola flag (a second setter is an
error), then applies the experiment's `override:`.

| Doc said (§1.1) | Shipped | Why |
|---|---|---|
| `model/ targets/ attack/` groups | `model/` (d6, d12, resnet18_full), `targets/` (cifar100_mm, coco_mm, flickr30k_mm, cifar100_img, coco_txt), `attack/` = 5 floor-derived `base_*` + paper methods `ig, ig_mmgia, gifd, gifd_mmgia, cwf, cwsf, cxgia, msgi` (inherit a base, flip only the USAGE §1 switches) | Group values are generated from the floors (the generator asserts floors sharing a group agree), so they are the committed behaviour, not a re-typing |
| Paper presets `experiment=cxgia_cifar_d6, …` | Group combinations (`model= targets= attack=`) + the per-dataset DCBA calibration in `targets.dcba` (paper l.1267, 1306); docs/EXPERIMENTS_v1.md §3 lists the commands | One file per grid cell would be ~100 near-copies; a combination is the cell |
| `experiment.naming_keys` | `run.flat.exp_name: ${attack.name}_${targets.name}_${model.name}` | Minimal, collision-free for the grid |
| — | `experiment=floor/<stem>` for the 9 floors in scope | T8: the groups reproduce each floor exactly (values **and types**), except the path keys and, for the stale unimodal floors, exactly the B31 keys they lack (mutation-checked) |
| Paths roots | `paths.flat.{output_dir, model_load_dir, data_path}` + `--data_path`, from env `CENSOR_DATA_ROOT` / `CENSOR_OUTPUT_ROOT` | Before step 7 the Hydra default inherited the floor's `/home/ubuntu/...` output_dir; `paths.output_root` was never read |
| Values the paper does not state | Inherited from the floors, flagged `OWNER` in the files; the IG budget is **mandatory** (`attack.budget.*: ???`) | The committed joint GAN-free budget (20/20) is a smoke value; `MultimodalJointGradientReconstructor.__init__` overwrites `max_iterations` with `max(img, txt)` |

Found while building it:
- **An OmegaConf merge does not let `???` overwrite a set value**: `img_max_iterations: ???` under `attack.flat` silently
  kept the base's 20. The mandatory values therefore live under `attack.budget` (absent from the base) and are
  interpolated; resolving raises. Regression-tested (T5).
- `to_container(resolve=True)` alone returns the string `'???'` for a missing value; the adapter passes `throw_on_missing`.
- Paper vs committed DCBA: the floors encode (l_p 13, σ 3) for CIFAR and (l_p 5, σ 5) for COCO/Flickr; the paper picks
  l_p 7 for COCO/Flickr. `attack=cxgia` uses the paper's l_p and σ 5 (l.1306); the floor presets keep the committed lists.

Not covered by groups (still runnable unchanged through the legacy shims + flat YAML): StyleGAN2, ResNet18/ImageNet,
FFHQ, the unimodal COCO/Flickr image and Flickr text floors, the `run_mm_rec.py` IMG_TXT floors (B18).

Proof: `golden: 10/10 identical` via `run_attack.py` on the rebased presets (`captures/phase1/step7_hydra/`); the legacy shims read no Hydra config and their code is unchanged since step 6h (`captures/phase1/step6h_legacy/`). Tests: 369 passed, 1 strict xfail (`image_norm`, OWNER)

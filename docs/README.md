# docs/ index

| Doc | What it is | Read it when |
|---|---|---|
| `REPO_PRACTICES_TRANSFER.md` | The practices and the phased migration plan (Phase 0 → 3) | Before any change during the migration |
| `PHASE0_SURVEY.md` | Phase-0a survey: code map, RNG order, bug evidence (B01–B30), hardcoded-value inventory | Before fixing a ledger item or refactoring a module |
| `main.tex` | The CXGIA paper draft the code supports | When a config or result must match the paper |
| `B11_UNREACHABLE_GRADIENT.md` | Ledger B11 explained: the text-gradient block the attack cannot match, the fix, its measured size | Before touching gradient matching, C_m / Q_m or early stopping |

Root-level legacy notes kept untouched (written before the migration; partly out of date, e.g. they say
"12 transformer blocks" for every victim): `QUICK_REFERENCE.md`, `RESNET_IMPLEMENTATION.md` (ResNet victim
variants).

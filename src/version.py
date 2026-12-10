"""Code version tag that enters every run key (prep_experiments B4).

The run key must not change with every commit (docs / tooling commits change nothing a run computes), but MUST change
when the numbers an attack computes can change. Bump CODE_VERSION in the same commit as any change to the attack,
the victim, the metrics or a preset's resolved values that is not already visible in the resolved config. Finished runs
keep their old key, so aggregation never mixes versions inside a cell (scripts/exp/aggregate.py refuses it).

History:
  p2a-2026-12-10   Phase 2 + prep Phase A (B46 side, B52 ResNet patch gate, B53 GradViT patch form, V4 hash)
"""
CODE_VERSION = "p2a-2026-12-10"

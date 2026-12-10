"""Named gradient subsets for MSGI (prep_experiments Phase C, F6).

A subset in `img_indices` / `txt_indices` may be written as `grp:<group>+<group>+...`, resolved against the victim at
run time (src/pipeline/attack_run.py), so one spec works for every seed and the run key shows the groups, not a list of
victim-specific parameter indices. The legacy strings (`def`, `fedcola_img_emb`, ...) are unchanged.

Groups (from the parameter names of the FedCola MoME victims):
  coarse  img_embedding (embeddings.0.*), txt_embedding (embeddings.1.*), img_blocks (blockses.0.*),
          txt_blocks (blockses.1.*), heads (*head*), norm (the shared final norm)
  fine    <coarse>.<child>: img_embedding.layer3 (ResNet stage), img_blocks.2 (ViT block 2), ...
In `full_resnet` victims the ViT image blocks are bypassed (zero gradient), so img_blocks groups are refused there, as
inversefed.indices_fedcola.select_indices_fedcola skips them.
"""
from __future__ import annotations

from collections import OrderedDict

PREFIX = "grp:"
_COARSE = (("embeddings.0.", "img_embedding"), ("embeddings.1.", "txt_embedding"),
           ("blockses.0.", "img_blocks"), ("blockses.1.", "txt_blocks"))


def _coarse_fine(name):
    for prefix, coarse in _COARSE:
        if name.startswith(prefix):
            child = name[len(prefix):].split(".")[0]
            return coarse, f"{coarse}.{child}"
    if "head" in name:
        return "heads", None
    if name.split(".")[0] == "norm":
        return "norm", None
    return "other", None


def param_groups(model):
    """OrderedDict group name -> sorted parameter indices (model.parameters() order), coarse and fine."""
    groups = OrderedDict()
    for i, (name, _) in enumerate(model.named_parameters()):
        coarse, fine = _coarse_fine(name)
        groups.setdefault(coarse, []).append(i)
        if fine is not None:
            groups.setdefault(fine, []).append(i)
    return groups


def is_group_spec(spec):
    return isinstance(spec, str) and spec.startswith(PREFIX)


def resolve_subset(model, spec):
    """`grp:a+b` -> sorted unique parameter indices; anything else is returned unchanged (legacy specs)."""
    if not is_group_spec(spec):
        return spec
    names = [n for n in spec[len(PREFIX):].split("+") if n]
    if not names:
        raise ValueError(f"empty subset spec {spec!r}")
    groups = param_groups(model)
    out = set()
    for n in names:
        if getattr(model, "full_resnet", False) and n.split(".")[0] == "img_blocks":
            raise ValueError(f"subset {spec!r}: {n} is bypassed in this full_resnet victim (zero gradient)")
        if n not in groups:
            raise ValueError(f"subset {spec!r}: unknown group {n!r}; known: {list(groups)}")
        out.update(groups[n])
    return sorted(out)


def msgi_candidates(model):
    """The MSGI candidate subsets of this victim, per modality: {'img': {label: spec}, 'txt': {label: spec}}.

    ViT image path: the paper's four (embedding, blocks, both, all parameters). ResNet image path (all of it is the
    image embedding): early / mid / late stages, the whole ResNet, all parameters. Text: the paper's four."""
    groups = param_groups(model)
    if getattr(model, "full_resnet", False):
        stage = lambda *c: PREFIX + "+".join(f"img_embedding.{x}" for x in c if f"img_embedding.{x}" in groups)
        img = {"early": stage("conv1", "bn1", "layer1"), "mid": stage("layer2", "layer3"),
               "late": stage("layer4", "projection"), "all_img": "fedcola_img_emb", "def": "def"}
    else:
        img = {"emb": "fedcola_img_emb", "blocks": "fedcola_img_block", "emb_blocks": "fedcola_img_block_img_emb",
               "def": "def"}
    txt = {"emb": "fedcola_txt_emb", "blocks": "fedcola_txt_block", "emb_blocks": "fedcola_txt_block_txt_emb",
           "def": "def"}
    return {"img": img, "txt": txt}

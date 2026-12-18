"""T7 reconstructor split (Phase-1 step 6, docs/PHASE1_REFACTOR_PLAN.md §1.7; frozen-copy pattern, transfer §8.2).

Reference: frozen_reconstruction_algorithms_528f595.py = `git show 528f595:inversefed/reconstruction_algorithms.py`
(byte-identical, blob 658426a8). Valid at every stage of the split:

T7a  every (class, method) the frozen module resolves — own or inherited — resolves on the live class to an
     AST-identical definition (so a mixin can never shadow an override, e.g. MJ.invert_biggan over GR's)
T7b  no class gained or lost a method
T7c  every top-level function / class body of the frozen module is reachable from the old module path,
     AST-identical; module constants are equal
T7d  every definition that now lives outside reconstruction_algorithms binds each global it reads to the SAME
     object the old module binds (a missing / different import would otherwise surface only on that branch)
T7e  frozen vs live, same seed: identical outputs and identical global RNG state afterwards
"""
from __future__ import annotations

import ast
import builtins
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import inversefed.reconstruction_algorithms as ra

FROZEN = Path(__file__).with_name("frozen_reconstruction_algorithms_528f595.py")
FROZEN_TEXT = FROZEN.read_text(encoding="utf-8")
FTREE = ast.parse(FROZEN_TEXT)

# The ONLY intended non-verbatim edits of step 6 (6h: hardcoded sizes / ids read from the artifacts).
# (frozen owner class, method) -> [(old, new, occurrences)]; applied to the frozen source inside that method only.
_DH_TOKENIZER = ("get_true_length(data_holder.get('ground_truth_text')[nn].unsqueeze(0))",
                 "get_true_length(data_holder.get('ground_truth_text')[nn].unsqueeze(0), "
                 "tokenizer=data_holder.get('bert_tokenizer'))", 1)
SUBSTITUTIONS = {
    ("GradientReconstructor", "init_dummy_z"): [("torch.randn(num_images, 128)", "torch.randn(num_images, G.config.z_dim)", 1)],
    ("GradientReconstructor", "init_var"): [
        ("torch.randint(0, 1000, (1,)), num_classes=1000",
         "torch.randint(0, self.G.config.num_classes, (1,)), num_classes=self.G.config.num_classes", 1),
        ("torch.FloatTensor(1, 1000)", "torch.FloatTensor(1, self.G.config.num_classes)", 1),
        ("one_hot(labels, num_classes=1000)", "one_hot(labels, num_classes=self.G.config.num_classes)", 1)],
    ("GradientReconstructor", "reconstruct_by_latentCode"): [_DH_TOKENIZER],
    ("MultimodalJointGradientReconstructor", "joint_reconstructor"): [_DH_TOKENIZER],
}


def _apply_substitutions(text: str) -> str:
    lines = text.split("\n")
    classes = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.ClassDef)}
    for (owner, meth), subs in SUBSTITUTIONS.items():
        node = next(m for m in classes[owner].body if isinstance(m, ast.FunctionDef) and m.name == meth)
        region = "\n".join(lines[node.lineno - 1:node.end_lineno])
        for old, new, n in subs:
            assert region.count(old) == n, f"substitution not found as documented in frozen {owner}.{meth}: {old}"
            region = region.replace(old, new)
        new_lines = region.split("\n")
        assert len(new_lines) == node.end_lineno - node.lineno + 1      # single-line edits only
        lines[node.lineno - 1:node.end_lineno] = new_lines
    return "\n".join(lines)


ETREE = ast.parse(_apply_substitutions(FROZEN_TEXT))       # expected live code = frozen + documented edits
F_CLASSES = {n.name: n for n in ETREE.body if isinstance(n, ast.ClassDef)}
F_FUNCS = {n.name: n for n in FTREE.body if isinstance(n, ast.FunctionDef)}
F_ASSIGNS = [n.targets[0].id for n in FTREE.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)]


def _own_methods(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    return {m.name: m for m in cls_node.body if isinstance(m, ast.FunctionDef)}


def _frozen_resolution(cls_name: str) -> dict[str, ast.FunctionDef]:
    """name -> frozen FunctionDef that an instance of cls_name would call (bases are frozen-module classes)."""
    node = F_CLASSES[cls_name]
    resolved: dict[str, ast.FunctionDef] = {}
    for base in reversed([ast.unparse(b) for b in node.bases]):
        if base in F_CLASSES:                          # external bases (nn.Module) are not ours to compare
            resolved.update(_frozen_resolution(base))
    resolved.update(_own_methods(node))
    return resolved


_TREES: dict[str, ast.Module] = {}


def _live_node(obj) -> ast.AST:
    """The def/class node of `obj`, parsed from its own source file (no dedent: that would alter docstrings)."""
    obj = inspect.unwrap(obj)
    path = inspect.getsourcefile(obj)
    if path not in _TREES:
        _TREES[path] = ast.parse(Path(path).read_text(encoding="utf-8"))
    first = inspect.getsourcelines(obj)[1]
    for node in ast.walk(_TREES[path]):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == obj.__name__:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            if start == first:
                return node
    raise LookupError(f"{obj!r} not found in {path}:{first}")


def _live_methods(cls) -> dict[str, object]:
    out = {}
    for klass in reversed(cls.__mro__):
        if klass.__module__ != ra.__name__ and not klass.__module__.startswith("src.attack"):
            continue                                   # object, nn.Module, ...
        out.update({k: v for k, v in vars(klass).items() if inspect.isfunction(v) or isinstance(v, staticmethod)})
    return out


CASES = [(c, m) for c in F_CLASSES for m in _frozen_resolution(c)]

# Phase-2 ledger fixes that intentionally change a method body (multi-line, so not a SUBSTITUTIONS entry). Their
# proof is not AST identity: the golden set with the default (`CLIP_grad_mode: legacy`) stays numerically
# identical, and the fix has its own tests. (frozen class, method) -> ledger id + where it is tested.
PHASE2_CHANGED = {
    ("GradientReconstructor", "_gradient_closure"): "B01 CLIP_grad_mode (tests/attack/test_clip_grad.py)",
    ("MultimodalJointGradientReconstructor", "_gradient_closure"): "B01 CLIP_grad_mode (tests/attack/test_clip_grad.py)",
    ("MultimodalJointGradientReconstructor", "invert_biggan"): "B04 joint_shared_recon: text matched on the GAN image",
    ("MultimodalJointGradientReconstructor", "joint_reconstructor"): "B05 joint_shared_recon: one optimiser per modality",
    ("GradientReconstructor", "gen_dummy_data"): "B33 deterministic area resize on CUDA (tests/attack/test_clip_grad.py)",
    ("MultimodalJointGradientReconstructor", "gen_dummy_data"): "B33 deterministic area resize on CUDA",
    ("FedAvgReconstructor", "gen_dummy_data"): "B33 deterministic area resize on CUDA",
    ("GradientReconstructor", "_score_trial"): "B11 match_reachable_only (tests/attack/test_reachable.py)",
    ("MultimodalJointGradientReconstructor", "reconstruct"): "B38 early_stop (tests/attack/test_early_stop.py); B40 tracker",
    ("MultimodalJointGradientReconstructor", "joint_inter_optimizer"): "B38 early_stop: convergence entry; B40 restart",
    ("MultimodalJointGradientReconstructor", "_score_trial"): "B11 match_reachable_only (tests/attack/test_reachable.py)",
    # B40: one added line records the chosen restart (self.last_optimal_index); the return value is unchanged
    ("GradientReconstructor", "choose_optimal"): "B40 records the chosen restart (tests/attack/test_text_convergence.py)",
    ("MultimodalJointGradientReconstructor", "choose_optimal"): "B40 records the chosen restart",
    ("FedAvgReconstructor", "choose_optimal"): "B40 records the chosen restart (inherited; FedAvg itself untouched, D4)",
    ("GradientReconstructor", "invert_biggan"): "B46 explicit CLIP closure side (tests/attack/test_phase_a.py)",
    ("FedAvgReconstructor", "invert_biggan"): "B46 explicit CLIP closure side (inherited; FedAvg itself untouched, D4)",
}
# Phase-2 additions to module constants (the frozen value plus exactly these keys).
PHASE2_CONSTANT_ADDITIONS = {"DEFAULT_CONFIG": {"CLIP_grad_mode": "full", "CLIP_text_tau": "auto",
                                                "joint_shared_recon": True, "CLIP_lambda_txt": "same",
                                                "match_reachable_only": True, "image_norm_from_input": True,
                                                "early_stop": "stop", "early_stop_conf_img": 0.975,  # B38
                                                "early_stop_conf_txt": 0.995, "early_stop_patience": 50,
                                                "early_stop_window": 1000, "early_stop_delta": 0.01,
                                                "early_stop_img_plateau": False, "early_stop_gan_txt_plateau": False,
                                                "text_convergence": "reported",
                                                "patch_prior_form": "gradvit",   # B53
                                                "clip_schedule": "legacy", "clip_warmup_theta": 0.9,   # prep C F2
                                                "clip_warmup_rho": 0.1, "clip_txt_gate": "none",    # F2, owner 2026-12-18
                                                "img_match_weight": 1.0,                              # F3
                                                "trace_every": 0, "trace_eval_every": 0,               # F1
                                                "fast_closure": False,                                 # lean closure
                                                "clip_cache": False,                                   # speed Phase 2
                                                "ys_screen": False, "ys_screen_prob": 0.5,             # BigGAN class
                                                "ys_lr": 0.0, "ys_tau_end": 1.0}}                      # (class_init.py)


@pytest.mark.parametrize("cls_name,meth", [
    pytest.param(c, m, marks=pytest.mark.skip(reason=f"Phase-2 change: {PHASE2_CHANGED[(c, m)]}"))
    if (c, m) in PHASE2_CHANGED else (c, m) for c, m in CASES], ids=[f"{c}.{m}" for c, m in CASES])
def test_t7a_methods_resolve_to_identical_definitions(cls_name, meth):
    live = inspect.getattr_static(getattr(ra, cls_name), meth)
    fn = live.__func__ if isinstance(live, staticmethod) else live
    assert ast.dump(_live_node(fn)) == ast.dump(_frozen_resolution(cls_name)[meth])


@pytest.mark.parametrize("cls_name", sorted(F_CLASSES))
def test_t7b_method_sets_unchanged(cls_name):
    assert set(_live_methods(getattr(ra, cls_name))) - PHASE2_NEW_METHODS == set(_frozen_resolution(cls_name))


# Phase-2 helper methods added to ClosureMixin (every reconstructor inherits them); nothing else is new.
PHASE2_NEW_METHODS = {"_match_target", "_log_unreachable",   # B11 (tests/attack/test_reachable.py)
                      "_image_area",                         # B12 (tests/attack/test_image_norm.py)
                      "_trace_line",                         # prep Phase C F1 (tests/attack/test_phase_c.py)
                      "_fast_plan", "_fast_match",           # lean closure (tests/attack/test_fast_closure.py)
                      "_clip_txt_gated"}                     # owner 2026-12-18 (tests/attack/test_clip_txt_gate.py)


@pytest.mark.parametrize("name", sorted(F_FUNCS))
def test_t7c_top_level_functions_identical(name):
    assert ast.dump(_live_node(getattr(ra, name))) == ast.dump(F_FUNCS[name])


@pytest.mark.parametrize("cls_name", sorted(F_CLASSES))
def test_t7c_class_level_statements_identical(cls_name):
    """Docstrings / class attributes (everything in the class body except methods) and the frozen bases."""
    live = getattr(ra, cls_name)
    frozen_rest = [ast.dump(s) for s in F_CLASSES[cls_name].body if not isinstance(s, ast.FunctionDef)]
    live_rest = [ast.dump(s) for s in _live_node(live).body if not isinstance(s, ast.FunctionDef)]
    assert live_rest == frozen_rest
    # direct bases, ignoring the step-6 mixins, are the frozen bases in the same order
    live_bases = [b.__name__ for b in live.__bases__ if b is not object and not b.__module__.startswith("src.attack")]
    assert live_bases == [ast.unparse(b).split(".")[-1] for b in F_CLASSES[cls_name].bases]   # nn.Module -> Module


@pytest.fixture(scope="module")
def frozen():
    """Execute the frozen copy as a sibling module of inversefed (its relative imports resolve there)."""
    spec = importlib.util.spec_from_file_location("inversefed._frozen_ra_528f595", FROZEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_t7c_module_constants_equal(frozen):
    for name in F_ASSIGNS:
        if name == "logger":
            assert ra.logger.name == "inversefed.reconstruction_algorithms"
            continue
        expected = getattr(frozen, name)
        if name in PHASE2_CONSTANT_ADDITIONS:
            assert not set(PHASE2_CONSTANT_ADDITIONS[name]) & set(expected), name
            expected = {**expected, **PHASE2_CONSTANT_ADDITIONS[name]}
        assert getattr(ra, name) == expected, name


def _free_names(node: ast.AST) -> set[str]:
    loads = {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
    stores = {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))}
    args = {a.arg for x in ast.walk(node) if isinstance(x, ast.arguments)
            for a in x.posonlyargs + x.args + x.kwonlyargs + [x.vararg, x.kwarg] if a is not None}
    return loads - stores - args


def _moved_definitions():
    seen = {}
    for cls_name in F_CLASSES:
        for meth, node in _frozen_resolution(cls_name).items():
            live = inspect.getattr_static(getattr(ra, cls_name), meth)
            fn = inspect.unwrap(live.__func__ if isinstance(live, staticmethod) else live)   # @torch.no_grad()
            seen[(fn.__module__, fn.__qualname__)] = (fn, node)
    for name, node in F_FUNCS.items():
        fn = getattr(ra, name)
        seen[(fn.__module__, fn.__qualname__)] = (fn, node)
    return [(k, v) for k, v in seen.items() if k[0] != ra.__name__]


MOVED = _moved_definitions()


@pytest.mark.skipif(not MOVED, reason="nothing moved yet")
@pytest.mark.parametrize("key,item", MOVED or [(None, None)], ids=[f"{k[0]}:{k[1]}" for k, _ in MOVED] or ["none"])
def test_t7d_moved_globals_bind_the_same_objects(key, item):
    fn, node = item
    for name in sorted(_free_names(node)):
        if hasattr(ra, name):
            assert name in fn.__globals__, f"{key}: global {name!r} is unbound after the move"
            assert fn.__globals__[name] is getattr(ra, name), f"{key}: global {name!r} binds a different object"
        elif hasattr(builtins, name):
            assert name not in fn.__globals__, f"{key}: builtin {name!r} is shadowed after the move"
        else:                                        # unresolved in the original too: must stay unresolved
            assert name not in fn.__globals__, f"{key}: {name!r} was a NameError before the move"


# ---- T7e functional, frozen vs live (pure pieces; the full closure is covered by the golden set) --------------
def _grads(seed=0, n=12):
    g = torch.Generator().manual_seed(seed)
    shapes = [(4, 3), (7,), (2, 2, 3), (5,), (3, 3), (6,), (2, 5), (4,), (3, 2), (8,), (2, 2), (9,)][:n]
    return [torch.randn(s, generator=g) for s in shapes]


@pytest.mark.parametrize("cost_fn", ["l2", "l1", "max", "sim", "compressed0.5", "sim_cmpr0.5"])
@pytest.mark.parametrize("indices", ["def", "top10", "first5", "last5", "batch", [0, 3, 5]])
@pytest.mark.parametrize("weights", ["equal", "linear", "exp"])
def test_t7e_reconstruction_costs(frozen, cost_fn, indices, weights):
    trial, target = [_grads(1), _grads(2)], _grads(3)
    torch.manual_seed(7)
    a = frozen.reconstruction_costs(trial, target, cost_fn=cost_fn, indices=indices, weights=weights)
    sa = torch.get_rng_state()
    torch.manual_seed(7)
    b = ra.reconstruction_costs(trial, target, cost_fn=cost_fn, indices=indices, weights=weights)
    assert torch.equal(torch.as_tensor(a), torch.as_tensor(b)) and torch.equal(sa, torch.get_rng_state())


@pytest.mark.parametrize("patch", [8, 16, 32])
def test_t7e_patch_prior(frozen, patch):
    x = torch.randn(2, 3, 64, 48, generator=torch.Generator().manual_seed(0))
    assert torch.equal(frozen.patch_prior_loss(x, patch), ra.patch_prior_loss(x, patch))


def test_t7e_quality_confidence_fusion(frozen):
    trial, target, idx = _grads(4), _grads(5), [0, 2, 4, 6]
    FG, LG = frozen.GradientReconstructor, ra.GradientReconstructor
    for m in ("compute_quality", "compute_confidence"):
        for a, b in ((trial, target), (target, target), ([t * 0 for t in trial], target)):
            assert torch.equal(getattr(FG, m)(None, a, b, idx), getattr(LG, m)(None, a, b, idx)), m
    e1, e2 = torch.randn(1, 8), torch.randn(1, 8)
    assert torch.equal(FG.compute_fused_embedding(None, e1, e2, 0.3, 0.7),
                       LG.compute_fused_embedding(None, e1, e2, 0.3, 0.7))


def _biggan_stub(z_dim=128, num_classes=1000):
    return SimpleNamespace(config=SimpleNamespace(z_dim=z_dim, num_classes=num_classes))


def _self(init_ys="rand", G=None):
    return SimpleNamespace(initial_z=None, device="cpu", config={"restarts": 3, "init_ys": init_ys, "gen_dataset": "I128"},
                           generative_model_name="BigGAN", num_images=1, G=G or _biggan_stub())


@pytest.mark.parametrize("init_ys,labels", [("rand", None), ("optim", None), ("label", torch.tensor([5]))])
def test_t7e_biggan_latent_and_class_init(frozen, init_ys, labels):
    """BigGAN-deep-256 geometry (128 / 1000): the 6h version reads it from G.config and matches the frozen literals."""
    out = []
    for mod in (frozen, ra):
        s = _self(init_ys)
        torch.manual_seed(11)
        z = mod.GradientReconstructor.init_dummy_z(s, s.G, "BigGAN", 1)
        mod.GradientReconstructor.init_var(s, labels)
        out.append((z, s.ys, s.gen_outs, torch.get_rng_state()))
    (za, ya, ga, ra_), (zb, yb, gb, rb_) = out
    assert torch.equal(za, zb) and za.requires_grad == zb.requires_grad
    assert all(torch.equal(x, y) for x, y in zip(ya, yb)) and len(ya) == len(yb) and ga == gb
    assert torch.equal(ra_, rb_)


def test_t7e_biggan_geometry_follows_the_generator():
    """6h: a generator with another latent / class size is now honoured instead of the hardcoded 128 / 1000."""
    for init_ys, labels, width in (("rand", None, 10), ("optim", None, 10), ("label", torch.tensor([3]), 10)):
        s = _self(init_ys, G=_biggan_stub(z_dim=120, num_classes=10))
        z = ra.GradientReconstructor.init_dummy_z(s, s.G, "BigGAN", 1)
        ra.GradientReconstructor.init_var(s, labels)
        assert z.shape == (1, 120) and all(y.shape == (1, width) for y in s.ys)


# ---- 6h text ids: [CLS]/[SEP] from the tokenizer ------------------------------------------------------------
def test_t7e_true_length_uses_tokenizer_ids():
    from utils.text_utils import get_true_length
    ids = torch.tensor([[0, 101, 7, 8, 9, 102, 0]])
    assert get_true_length(ids) == 5                                               # bert-base-uncased default
    assert get_true_length(ids, tokenizer=SimpleNamespace(cls_token_id=101, sep_token_id=102)) == 5
    assert get_true_length(torch.tensor([[0, 5, 7, 6, 0]]), tokenizer=SimpleNamespace(cls_token_id=5, sep_token_id=6)) == 3
    assert get_true_length(ids, tokenizer=SimpleNamespace(cls_token_id=5, sep_token_id=6)) == 0


def test_t7e_bert_base_uncased_ids_are_the_old_literals():
    """The run loop loads bert-base-uncased; its ids must equal the literals the old code used (skip if not cached)."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased not in the local HF cache")
    assert (tok.cls_token_id, tok.sep_token_id) == (101, 102)

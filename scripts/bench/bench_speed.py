"""Speed benchmark harness (docs/speed_optimizations.md Phase 1). Tooling only: runs the real attack
(scripts/run_attack.py, in-process) on a fixed bench, optionally with candidate patches applied by monkeypatching, and
appends one JSON record per run to <out>/results.jsonl. Attack code is not modified.

    python scripts/bench/bench_speed.py run --bench B-GAN [--cand tf32,bf16prior] [--attrib] [--profile 40] [--tag t]
    python scripts/bench/bench_speed.py percall            # per-call error of the C1 candidates (GPU)
    python scripts/bench/bench_speed.py summary            # results.jsonl -> summary.csv + a table

Benches (COCO, d6, 1 target, paper presets, so fast_closure on):
  B-GAN    CXGIA       dcba.total=260 (13 stages x 20 steps), 1 restart
  B-GIFD   GIFD        same
  B-IG     IG+MMGIA    500 / 500 steps
  B-PROBE  MSGI probe  1000 / 1000 steps (X05 probe length), image subset emb_blocks
  B-JOB    CXGIA       dcba.total=260, 4 restarts (startup / eval / per-restart shares of a full job)
Modes: plain = timing only; --attrib = synchronised timers per component (inflates the total: use for shares only);
--profile N = torch.profiler over N closures from closure 60 (GPU kernel time, launches, syncs).
Candidates (--cand, comma list): tf32 (P3), bf16prior (P4: BigGAN + CLIP under bf16 autocast), chlast (P5: BigGAN
channels_last), compile_clip / compile_gan (P6), fused_adam (P7). P14 (determinism off) is a Hydra override:
  ... run --bench B-GAN -- attack.flat.deterministic=false
"""
from __future__ import annotations

import time

T_PROC = time.time()                     # before the heavy imports

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import runpy  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

COMMON = ["targets=coco_mm", "targets.flat.num_exp=1", "model=fedcola_d6", "attack.flat.restarts=1"]
BENCHES = {
    "B-GAN": ["attack=cxgia", "attack.flat.dcba.total=260"],
    "B-GIFD": ["attack=gifd", "attack.flat.dcba.total=260"],
    "B-IG": ["attack=ig_mmgia", "attack.budget.img_max_iterations=500", "attack.budget.txt_max_iterations=500"],
    "B-PROBE": ["attack=msgi", "attack.flat.img_max_iterations=1000", "attack.flat.txt_max_iterations=1000",
                "attack.flat.img_indices=fedcola_img_block_img_emb"],
    "B-JOB": ["attack=cxgia", "attack.flat.dcba.total=260", "attack.flat.restarts=4"],
}
CANDS = ("tf32", "bf16prior", "chlast", "compile_clip", "compile_gan", "fused_adam",
         "sdpa_fast", "cudnn_bench", "nondet_algos",   # P14 split: one part of B33's determinism each
         "cublas_default")                             # P14: determinism on, CUBLAS_WORKSPACE_CONFIG not set


# ------------------------------------------------------------------------------------------------ run
def cmd_run(a, extra):
    import torch

    import src.attack.closure as Cl
    import src.attack.joint as J
    from src.attack.gifd import GIFDMixin
    from src.attack.trace import Tracer

    if a.threads:                                            # P1: intra-op CPU threads of this job
        torch.set_num_threads(a.threads)
    cands = [c for c in (a.cand or "").split(",") if c]
    bad = set(cands) - set(CANDS)
    if bad:
        raise SystemExit(f"unknown candidate(s) {bad}; known {CANDS}")
    rec = {"bench": a.bench, "cands": cands, "tag": a.tag, "extra": extra, "attrib": a.attrib,
           "profile": a.profile, "omp": os.environ.get("OMP_NUM_THREADS"), "threads": torch.get_num_threads()}
    T, N = defaultdict(float), defaultdict(int)
    st = {"closures": defaultdict(int), "t_first": None, "t_rec0": None, "t_rec1": None, "cpu_rec0": None,
          "cpu_rec1": None, "prof": None, "prof_t0": None, "n": 0, "compile_s": 0.0}

    def sync():
        torch.cuda.synchronize()

    def timed(name, fn):
        def w(*args, **kw):
            if not a.attrib:
                return fn(*args, **kw)
            sync(); t = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                sync(); T[name] += time.perf_counter() - t; N[name] += 1
        w.__wrapped__ = fn
        return w

    # ---- candidates
    split = [c for c in ("sdpa_fast", "cudnn_bench", "nondet_algos", "cublas_default") if c in cands]
    if split:                                                # P14 split: undo ONE part of _apply_determinism
        import src.pipeline.attack_run as AR
        orig_det = AR._apply_determinism

        def det(config, logger):
            orig_det(config, logger)
            if "cublas_default" in split:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
                rec["cublas_initialized_before"] = bool(torch.cuda.is_initialized())
            if "sdpa_fast" in split:
                torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
            if "cudnn_bench" in split:
                torch.backends.cudnn.benchmark = True; torch.backends.cudnn.deterministic = False
            if "nondet_algos" in split:
                torch.use_deterministic_algorithms(False)
        AR._apply_determinism = det
    if "tf32" in cands:                                      # P3 (cuDNN TF32 is already on by default)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    bf16 = "bf16prior" in cands

    def autocast_float(fn):
        def w(*args, **kw):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fn(*args, **kw)
            return out.float() if torch.is_tensor(out) else out
        return w

    orig_gen = GIFDMixin.gen_dummy_data

    def gen(self, G, *args, **kw):
        if "chlast" in cands and not getattr(G, "_bench_cl", False):
            G.to(memory_format=torch.channels_last); G._bench_cl = True
        if "compile_gan" in cands and not getattr(self, "_bench_cg", False):
            self._bench_cg = True
            self.G_io.forward = torch.compile(self.G_io.forward)
        if bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = orig_gen(self, G, *args, **kw)
            return out.float()
        return orig_gen(self, G, *args, **kw)
    GIFDMixin.gen_dummy_data = timed("biggan_fwd", gen)

    for name in ("clip_image_embedding", "clip_text_embedding", "clip_text_embedding_st"):
        fn = getattr(Cl, name)
        if bf16:
            fn = autocast_float(fn)
        setattr(Cl, name, timed(name, fn))
    if "compile_clip" in cands:
        orig_cie = Cl.clip_image_embedding

        def cie(clip_model, *args, **kw):
            if not getattr(clip_model, "_bench_cc", False):
                clip_model._bench_cc = True
                t = time.perf_counter()
                clip_model.vision_model = torch.compile(clip_model.vision_model)
                st["compile_s"] += time.perf_counter() - t
            return orig_cie(clip_model, *args, **kw)
        Cl.clip_image_embedding = cie
    if "fused_adam" in cands:
        orig_adam_init = torch.optim.Adam.__init__

        def adam_init(self, params, *args, **kw):
            kw.setdefault("fused", True)
            orig_adam_init(self, params, *args, **kw)
        torch.optim.Adam.__init__ = adam_init

    Cl.de_embed_text = timed("de_embed_text", Cl.de_embed_text)
    Cl.TV = timed("tv", Cl.TV)
    Cl.patch_prior = timed("patch_prior", Cl.patch_prior)
    Cl.ClosureMixin._fast_match = timed("victim_grad_and_terms", Cl.ClosureMixin._fast_match)
    Tracer.evaluate = timed("trace_eval", Tracer.evaluate)
    Tracer.write = timed("trace_write", Tracer.write)
    torch.optim.Adam.step = timed("adam_step", torch.optim.Adam.step)
    orig_backward = torch.Tensor.backward
    torch.Tensor.backward = timed("backward", orig_backward)
    import src.attack.early_stop as ES
    ES.EarlyStopRun.observe = timed("early_stop_observe", ES.EarlyStopRun.observe)

    orig_rec = J.JointMixin.reconstruct

    def reconstruct(self, *args, **kw):
        sync(); st["t_rec0"] = time.time(); st["cpu_rec0"] = sum(os.times()[:2])
        torch.cuda.reset_peak_memory_stats()
        try:
            return orig_rec(self, *args, **kw)
        finally:
            sync(); st["t_rec1"] = time.time(); st["cpu_rec1"] = sum(os.times()[:2])
            rec["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            rec["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
    J.JointMixin.reconstruct = reconstruct

    orig_gc = Cl.ClosureMixin._gradient_closure

    def gradient_closure(self, *args, **kw):
        inner = orig_gc(self, *args, **kw)
        side = kw.get("side") or "?"
        if a.attrib and not getattr(self.model.__class__, "_bench_fw", False):
            self.model.__class__._bench_fw = True
            self.model.__class__.forward = timed("victim_fwd", self.model.__class__.forward)

        def closure():
            n = st["n"]; st["n"] += 1; st["closures"][side] += 1
            if st["t_first"] is None:
                st["t_first"] = time.time()
            if a.profile and n == 60:
                from torch.profiler import ProfilerActivity, profile
                sync(); st["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                st["prof"].__enter__(); st["prof_t0"] = time.perf_counter()
            if a.attrib:
                sync(); t = time.perf_counter()
            out = inner()
            if a.attrib:
                sync(); T[f"closure_{side}"] += time.perf_counter() - t; N[f"closure_{side}"] += 1
            if a.profile and n == 60 + a.profile - 1:
                sync(); wall = time.perf_counter() - st["prof_t0"]
                p = st["prof"]; p.__exit__(None, None, None)
                rec["prof"] = _prof_stats(p, wall, a.profile)
            return out
        return closure
    Cl.ClosureMixin._gradient_closure = gradient_closure

    sys.argv = ["scripts/run_attack.py"] + COMMON + BENCHES[a.bench] + extra
    t_main = time.time()
    err = None
    try:
        runpy.run_path(str(REPO / "scripts/run_attack.py"), run_name="__main__")
    except SystemExit as e:
        err = None if e.code in (0, None) else f"SystemExit {e.code}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    t_end = time.time()
    c = dict(st["closures"])
    steps = max(c.values()) if c else 0
    restarts = 4 if a.bench == "B-JOB" else 1
    rec.update({
        "error": err, "closures": c, "steps_per_restart": steps / restarts if steps else 0,
        "t_imports": t_main - T_PROC, "t_startup": (st["t_rec0"] or t_end) - T_PROC,
        "t_attack": (st["t_rec1"] - st["t_rec0"]) if st["t_rec1"] else None,
        "t_post": (t_end - st["t_rec1"]) if st["t_rec1"] else None, "t_total": t_end - T_PROC,
        "cpu_pct_attack": 100 * (st["cpu_rec1"] - st["cpu_rec0"]) / (st["t_rec1"] - st["t_rec0"]) if st["t_rec1"] else None,
        "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "compile_s": st["compile_s"],
    })
    if rec["t_attack"] and steps:
        rec["s_per_step_restart"] = rec["t_attack"] / steps     # steps = closures of the busiest side, all restarts
    if a.attrib:
        rec["attrib_s"] = dict(T); rec["attrib_n"] = dict(N)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[bench] {a.bench} {cands} {a.tag}: attack {rec['t_attack']} s, {rec.get('s_per_step_restart')} s/step, "
          f"startup {rec['t_startup']:.1f} s, post {rec['t_post']} s, peak {rec.get('peak_alloc_gb')} GB, "
          f"cpu {rec['cpu_pct_attack']} %, err {err}", flush=True)


def _prof_stats(p, wall, n):
    import re
    ka = p.key_averages()
    m = re.search(r"Self CUDA time total: ([0-9.]+)(us|ms|s)", ka.table(row_limit=1))
    unit = {"us": 1e-6, "ms": 1e-3, "s": 1.0}
    gpu = float(m.group(1)) * unit[m.group(2)] if m else None
    cnt = {e.key: (e.count, e.cpu_time_total / 1e6) for e in ka}
    launches = sum(cnt.get(k, (0, 0))[0] for k in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel",
                                                   "cuLaunchKernelEx"))
    item = cnt.get("aten::_local_scalar_dense", (0, 0.0))
    syncs = sum(cnt.get(k, (0, 0))[0] for k in ("cudaStreamSynchronize", "cudaDeviceSynchronize"))
    return {"wall": wall, "closures": n, "gpu_s": gpu, "gpu_busy_pct": 100 * gpu / wall if gpu else None,
            "launches_per_closure": launches / n, "item_per_closure": item[0] / n, "item_cpu_s": item[1],
            "sync_calls_per_closure": syncs / n}


# ------------------------------------------------------------------------------------------------ percall
def cmd_percall(a, _extra):
    """Per-call error of the C1 candidates on the real components (GPU): TF32 on the matching cost / its image
    gradient; bf16 autocast on BigGAN (image, latent gradient) and CLIP (embeddings, CLIP loss, image gradient)."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(REPO / "scripts" / "exp"))
    import msgi
    from inversefed.indices_fedcola import select_indices_fedcola
    from src.attack import fast_match as fm

    dev = "cuda"
    res = {}
    torch.manual_seed(0)
    model, _ = msgi.build_victim("fedcola_d6")
    model = model.to(dev).eval()
    params = list(model.parameters())
    one = torch.tensor([1.0], device=dev)
    gt = torch.randn(1, 3, 224, 224, device=dev); tok = torch.randint(1000, 20000, (1, 20), device=dev)
    tg = torch.autograd.grad(F.cosine_embedding_loss(*model([gt, tok], feat_out=True), one), params, allow_unused=True)
    tg = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(tg, params)]
    x0 = torch.randn(1, 3, 224, 224, device=dev) * 0.5; t0 = torch.randn(1, 20, 384, device=dev) * 0.02
    plan = fm.make_plan(model, "fedcola_img_block_img_emb", True)

    def match(prec):
        torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
        torch.set_float32_matmul_precision("high" if prec == "tf32" else "highest")
        x = x0.clone().requires_grad_(True)
        g = torch.autograd.grad(F.cosine_embedding_loss(*model([x, t0], feat_out=True), one),
                                [params[k] for k in plan.need], create_graph=True, allow_unused=True)
        grads = dict(zip(plan.need, g)); c = fm.TargetCache()
        cost = fm.sim_cost(grads, tg, plan.sub, c)
        ci = fm.confidence(grads, tg, plan.img_all, c)
        cost.backward()
        return float(cost), float(ci), x.grad.detach().clone()
    c32, ci32, g32 = match("fp32"); ctf, citf, gtf = match("tf32")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.set_float32_matmul_precision("highest")
    res["P3_tf32"] = {"cost_rel_err": abs(ctf - c32) / abs(c32), "C_img_abs_err": abs(citf - ci32),
                      "dx_cosine": float(F.cosine_similarity(g32.flatten(), gtf.flatten(), dim=0)),
                      "dx_rel_err": float((gtf - g32).norm() / g32.norm()), "cost": c32}

    from inversefed.genmodels.imagenet_biggan_io import model as bg
    G = bg.BigGAN.from_pretrained(os.path.join(os.environ["CENSOR_BIGGAN_DIR"], "biggan-deep-256")).to(dev).eval()
    G.requires_grad_(False)
    z0 = torch.randn(1, 128, device=dev); ys = torch.rand(1, 1000, device=dev)

    def gan(mode, cl=False):
        G.start_layer, G.end_layer = 0, 13
        if cl:
            G.to(memory_format=torch.channels_last)
        z = z0.clone().requires_grad_(True)
        if mode == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                img, _ = G(z, ys, 1)
            img = img.float()
        else:
            img, _ = G(z, ys, 1)
        (img * torch.linspace(-1, 1, img.numel(), device=dev).view_as(img)).sum().backward()
        if cl:
            G.to(memory_format=torch.contiguous_format)
        return img.detach(), z.grad.detach().clone()
    i32, gz32 = gan("fp32"); i16, gz16 = gan("bf16"); icl, gzcl = gan("fp32", cl=True)
    res["P4_bf16_biggan"] = {"img_max_abs_err": float((i16 - i32).abs().max()), "img_mean_abs_err": float((i16 - i32).abs().mean()),
                             "img_range": [float(i32.min()), float(i32.max())],
                             "dz_cosine": float(F.cosine_similarity(gz32.flatten(), gz16.flatten(), dim=0))}
    res["P5_chlast_biggan_fp32"] = {"img_max_abs_err": float((icl - i32).abs().max()),
                                    "dz_cosine": float(F.cosine_similarity(gz32.flatten(), gzcl.flatten(), dim=0))}

    from transformers import CLIPModel, CLIPTokenizer
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval(); clip.requires_grad_(False)
    tokz = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    xi0 = (i32.clamp(-1, 1) + 1) / 2
    xi0 = F.interpolate(xi0, size=224, mode="bilinear", align_corners=False)
    toks = tokz(["two black suitcases on a white floor"], return_tensors="pt").to(dev)

    def clipf(mode):
        xi = xi0.clone().requires_grad_(True)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if mode == "bf16" else torch.autocast("cuda", enabled=False)
        with ctx:
            zi = clip.get_image_features(pixel_values=xi).float(); zt = clip.get_text_features(**toks).float()
        zi, zt = F.normalize(zi, dim=-1), F.normalize(zt, dim=-1)
        loss = 1 - (zi * zt).sum()
        loss.backward()
        return zi.detach(), zt.detach(), float(loss), xi.grad.detach().clone()
    a32, b32, l32, gx32 = clipf("fp32"); a16, b16, l16, gx16 = clipf("bf16")
    res["P4_bf16_clip"] = {"img_emb_cosine": float((a32 * a16).sum()), "txt_emb_cosine": float((b32 * b16).sum()),
                           "clip_loss_fp32": l32, "clip_loss_abs_err": abs(l16 - l32),
                           "dimg_cosine": float(F.cosine_similarity(gx32.flatten(), gx16.flatten(), dim=0))}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "percall.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


# ------------------------------------------------------------------------------------------------ summary
def cmd_summary(a, _extra):
    import csv
    rows = [json.loads(s) for s in open(Path(a.out) / "results.jsonl")]
    keys = ["bench", "tag", "cands", "extra", "attrib", "omp", "error", "steps_per_restart", "s_per_step_restart",
            "t_imports", "t_startup", "t_attack", "t_post", "t_total", "peak_alloc_gb", "peak_reserved_gb",
            "max_rss_gb", "cpu_pct_attack", "compile_s"]
    with open(Path(a.out) / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys + ["gpu_busy_pct", "launches_per_closure", "item_per_closure"])
        for r in rows:
            p = r.get("prof") or {}
            w.writerow([json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for k in keys]
                       + [p.get("gpu_busy_pct"), p.get("launches_per_closure"), p.get("item_per_closure")])
    for r in rows:
        print(f"{r['bench']:8s} {r.get('tag') or '':14s} {','.join(r['cands']) or '-':22s} {' '.join(r['extra'])[:30]:30s} "
              f"s/step {r.get('s_per_step_restart') or 0:.4f} attack {r.get('t_attack') or 0:7.1f} "
              f"startup {r.get('t_startup') or 0:5.1f} post {r.get('t_post') or 0:5.1f} err {r.get('error')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "percall", "summary"))
    ap.add_argument("--bench", choices=sorted(BENCHES), default="B-GAN")
    ap.add_argument("--cand", default="")
    ap.add_argument("--attrib", action="store_true")
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = PyTorch default)")
    ap.add_argument("--out", default=str(REPO / "captures/prep/speed"))
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--"); extra = argv[i + 1:]; argv = argv[:i]
    a = ap.parse_args(argv)
    {"run": cmd_run, "percall": cmd_percall, "summary": cmd_summary}[a.cmd](a, extra)


if __name__ == "__main__":
    main()

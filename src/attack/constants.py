"""Module constants shared by the reconstructor parts (image sizes per dataset, save interval).

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""


imsize_dict = {
    'ImageNet': 224, 'I128':128, 'I64': 64, 'I32':32,
    'CIFAR10':32, 'CIFAR100':32, 'CIFAR100_MM':224, 'FFHQ':512, 'FFHQ64':64,
    'CA256': 256, 'CA128': 128, 'CA64': 64, 'CA32': 32, 
    'PERM64': 64, 'PERM32': 32, 'IMAGENET_IO' : 64, 'OOD_IMAGENET' : 64,
    'OOD_FFHQ' : 64,
    'Coco' : 224, 'Coco_img' : 224,
    'Coco_txt' : 224, 'Flickr30k' : 224, 'Flickr30k_img' : 224, 'Flickr30k_txt' : 224,
}


save_interval=100


# B01 (Phase 2): how the CLIP cross-modal terms send a gradient (flat key `CLIP_grad_mode`, default `full`).
#   full    paper Alg. 1 on BOTH modalities: the image-subset closure differentiates CLIP(image) (text embedding = target),
#           the text-subset closure differentiates CLIP(text) through a straight-through soft-token surrogate
#           (cross_modal.clip_text_embedding_st, temperature `CLIP_text_tau`; image embedding = target). w_m and
#           lambda(t) are scalars (detached).
#   image   as `full`, but the text gets no CLIP gradient (ablation: image-side prior only).
#   legacy  the pre-fix behaviour, numerically unchanged (golden set): CLIP embeddings are constants (detach -> numpy ->
#           processor -> no_grad); the term acts only through the fusion weights w_m / lambda(t), which are
#           differentiable gradient-agreement scores (a hidden extra gradient-matching term).
CLIP_GRAD_MODES = ("full", "image", "legacy")

# The Phase-2 switches set to their PRE-FIX values: adding these flat keys to a config reproduces the behaviour before
# B01 / B04 / B05 / B33 (the golden presets carry them; tests/config/test_adapter_equality.py allows exactly these).
# Hydra: +attack.flat.CLIP_grad_mode=legacy +attack.flat.joint_shared_recon=false +attack.flat.deterministic=false
# (with a paper preset, also attack.flat.set_seed=<123 for GAN-based, null for GAN-free>, attack.clip_lambda_img=0.01
# and attack.clip_lambda_txt=same — B37's per-side lambda; the golden presets build on the base_* floors, which leave
# CLIP_lambda_txt at the reconstructor default 'same', so it needs no pin there).
# `project`: B36 — the committed floors set `project: true` (GIFD/ILO spherical projection of z), but the run loop's
# key whitelist dropped it, so every pre-fix run used the reconstructor default False; Phase 2 passes it through.
# `norm_from_victim` (B02) / `metrics_pixel_space` (B03): read by the run loop (src/pipeline/image_space.py).
# `match_reachable_only` (B11): the pre-fix closure matched / scored the target gradient of parameters the dummy input
# can never reach (the BERT word-embedding table), see src/attack/closure.py:reachable_target.
# `image_norm_from_input` (B12): the pre-fix image_norm / group_lazy divisor was imsize_dict[dataset]**2 (32**2 for the
# unimodal CIFAR100 client, whose images are 224 x 224), see src/attack/closure.py:image_area.
# `early_stop` (B38): every pre-fix run spent its full budget, see src/attack/early_stop.py.
# `text_metrics` (B16): BLEU / ROUGE on the raw strings incl. [CLS] / [SEP] / [PAD], see src/pipeline/text_metrics.py.
# `text_convergence` (B40): one length / exact-match record shared by the restarts, GAN-free only, every 50 iterations,
# see src/attack/text_convergence.py.
# `patch_prior_form` (B53): the pre-fix patch prior summed SQUARED boundary differences; GradViT's Eq. 8 (default now)
# sums the l2 norm per boundary, see src/attack/priors.py.
# `patch_prior_vit_only` (B52): the pre-fix run loop applied the patch prior to victims without patches (ResNet image
# path) with the name-rule patch size (8 for `mome_resnet18_full`); the run loop now switches it off there.
LEGACY_PINS = {"CLIP_grad_mode": "legacy", "joint_shared_recon": False, "deterministic": False, "project": False,
               "norm_from_victim": False, "metrics_pixel_space": False, "match_reachable_only": False,
               "image_norm_from_input": False, "early_stop": "none",
               "text_metrics": "legacy", "text_convergence": "legacy",
               "patch_prior_form": "squared", "patch_prior_vit_only": False}

# B10: the values `CLIP_confidence_schedule` / `CLIP_conf_shed_decay` accept (src/attack/closure.py); anything else is
# rejected at startup (src/config/validate.py) and in the closure (it used to fall back to global_avg / exponential).
CLIP_CONF_SCHEDULES = (False, "global_avg", "global_min", "modality_specific")
CLIP_CONF_DECAYS = ("exponential", "bell")
# B38: the values `early_stop` accepts (src/attack/early_stop.py): none = pre-B38 loops, trace = log only, stop.
EARLY_STOP_MODES = ("none", "trace", "stop")
# B16: the values `text_metrics` accepts (src/pipeline/text_metrics.py): clean = the caption only, legacy = raw strings.
TEXT_METRICS_MODES = ("clean", "legacy")
# B40: the values `text_convergence` accepts (src/attack/text_convergence.py).
TEXT_CONVERGENCE_MODES = ("reported", "legacy")
# prep Phase C, F2: lambda_cross(t) of the CWSF term (`clip_schedule`, src/attack/schedules.py). `legacy` = the
# CLIP_confidence_schedule path as before F2 (DEFAULT_CONFIG, golden); the others are the X02 ablation levels.
CLIP_SCHEDULES = ("legacy", "none", "constant", "cosine_t", "exp_conf", "warmup_conf")
# Owner 2026-12-18 (after X02, B37): `clip_txt_gate` of the CWSF term. none = the text side keeps its CLIP term for the
# whole run; conf = the text-side term is switched off (latched per restart) once C_txt >= early_stop_conf_txt.
CLIP_TXT_GATES = ("none", "conf")
# prep Phase C, F7: defences on the OBSERVED gradient only (src/defences/; the attacker does not know about them).
DEFENCES = ("none", "dp_gauss", "topk")

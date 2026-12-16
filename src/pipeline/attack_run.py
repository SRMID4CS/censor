"""Shared attack run loop for the multimodal gradient-inversion entry points (Phase-1 step 3).

GENERATED VERBATIM from run_joint_mm_rec.py (commit 528f595, tag tdsc-before-refactor-v1): the module-level
imports, helpers and parser are copied unchanged, and the `if __name__ == "__main__":` body became `run()`.
The only edits are the six places where run_mm_rec.py differed (docs/PHASE1_REFACTOR_PLAN.md §1.3), each
behind `variant`:

  1. the `optim: joint` config branch exists only for variant='joint';
  2. true gradient: joint uses allow_unused=True and None->0; mm uses plain autograd.grad;
  3. gradient norm: joint over non-zero tensors; mm over all tensors;
  4. reconstructor: joint -> MultimodalJointGradientReconstructor; mm -> GradientReconstructor;
  5. mm passes `labels_to_support` (None for IMG_TXT, else the labels) and logs it;
  6. joint passes None as labels to reconstruct().

Nothing else changed: statement order, RNG consumption, float-op order and outputs are those of the
originals (proved by scripts/verify_refactor_equivalence.py on the golden set). Known bugs inside this code
are ledgered in ROADMAP.md and deliberately NOT fixed here (Phase 2).

Callers: run_joint_mm_rec.py (variant='joint'), run_mm_rec.py (variant='mm'), scripts/run_attack.py.

Step 4 (after generation): the `--model_name` substring patch-size rule and the dataset-name dummy-caption
shape `(10|20, 384)` are replaced by src/models/resolve.py (values read from the victim, returned only when
equal to the legacy rule, else legacy + WARNING), and the preflight gates of src/attack/gates.py run after the
victim and the generator are built.

Step 5: `run()` wraps the body (now `_run()`) to write the additive run records of src/pipeline/run_records.py
(legacy_config.yml, cli_args.json, target_selection.json, runtime_report.json in `finally`, and config.yaml/
config.txt from the Hydra entry). Three record calls sit in the body; none draws RNG or touches a value.
"""
import os

from utils.data_holder import DataHolder
#limit the visual gpus
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torchvision
import torch.nn as nn
import yaml
import numpy as np

import inversefed
torch.backends.cudnn.benchmark = inversefed.consts.BENCHMARK

from collections import defaultdict
import datetime
import time

import json
import hashlib
import csv
import copy
import pickle
import defense
import lpips

import datetime
import logging

from FedCola.src.fedcola_options import add_fedcola_args
import FedCola.src.models.mome

from utils.text_utils import de_embed_text
from transformers import BertTokenizer

import evaluate

# Phase-1 step 4: geometry read from the victim/generator + preflight gates (pure reads, no RNG)
from src.models.resolve import has_image_path, image_patch_embed, resolve_patch_size, resolve_txt_shape
from src.pipeline.batch_match import match_to_ground_truth, per_image_metrics   # F10 (batch > 1)
from src.models.victim_state import load_victim_state   # F11 (trained victims)
from src.attack.gates import (assert_batch_size_one, assert_generator_geometry, assert_subsets_nonempty,
                              assert_victim_input_size)
# Phase-1 step 5: additive run records (new files in the run dir only; pure writes, no RNG)
from src.pipeline.run_records import RunRecords
from src.pipeline.image_space import image_metrics, victim_norm_stats
from src.pipeline import text_metrics


def init_logger(output_dir, log_level=logging.INFO):
    """Initialize and configure the root logger."""
    # Configure the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # File Handler
    fh = logging.FileHandler(os.path.join(output_dir, "main.log"))
    fh.setLevel(log_level)
    fh_formatter = logging.Formatter('%(message)s')  # Only message content
    fh.setFormatter(fh_formatter)
    root_logger.addHandler(fh)

    # Stream Handler (Console)
    sh = logging.StreamHandler()
    sh.setLevel(log_level)
    sh_formatter = logging.Formatter('%(message)s')  # Only message content
    sh.setFormatter(sh_formatter)
    root_logger.addHandler(sh)

    root_logger.info("-" * 80)

    return root_logger

nclass_dict = {'I32': 1000, 'I64': 1000, 'I128': 1000, 
               'CIFAR10': 10, 'CIFAR100': 100, 'CIFAR100_MM': 100, 'CA': 8, 'ImageNet':1000, 'IMAGENET_IO' : 1000,
               'FFHQ': 10, 'FFHQ64': 10, 'FFHQ128': 10, 'OOD_FFHQ':10, 'OOD_IMAGENET':1000,
               'Coco': 25499, 'Coco_img': 25499, 'Coco_txt': 25499,
               'Flickr30k': 31783, 'Flickr30k_img': 31783, 'Flickr30k_txt': 31783,
               }


def build_parser():
    """The entry scripts' CLI: inversefed.options() + the shared flags + FedCola flags (unchanged)."""
    parser = inversefed.options()

    # parser.add_argument('--seed', default=1234, type=float, help='Local learning rate for federated averaging')
    parser.add_argument('--batch_size', default=4, type=int, help='Number of mini batch for federated averaging')
    parser.add_argument('--local_lr', default=1e-4, type=float, help='Local learning rate for federated averaging')
    parser.add_argument('--checkpoint_path', default='', type=str, help='Local learning rate for federated averaging')
    parser.add_argument('--gan', default='stylegan2', type=str, help='GAN model option:[stylegan2, biggan]')
    parser.add_argument('--config', default='./config_stylegan2', type=str, help='Path of selected config file.')

    parser.add_argument('--patch_size', default=16, type=int, help='Patch size of the model. Auto inferred from model name if not set.')

    # Add Args for FedCola

    parser = add_fedcola_args(parser)
    return parser


def parse_args(argv=None):
    """Parse argv (default: sys.argv[1:]) exactly as the entry scripts did at import time."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.target_id is None:
        args.target_id = 0
    args.save_image = True
    return args


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    f.close()
    return config

def save_experiment_config(config_path, save_dir):
    # Generate a unique identifier for the experiment
    experiment_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    saved_config_file = os.path.join(save_dir, f"experiment_config_{experiment_id}.yml")

    # Read and save a copy of the configuration
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    with open(saved_config_file, 'w') as file:
        yaml.dump(config, file)

    return saved_config_file



def log_model_dropout_rates(model, logger):
    """Logs the dropout rates of all dropout and DropPath layers in the model."""
    dropout_layers = []
    droppath_layers = []
    # DropPath may be from timm or custom, so check by class name
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout):
            dropout_layers.append((name, module.p))
        elif module.__class__.__name__ == 'DropPath':
            # DropPath usually has attribute drop_prob or drop_path_rate
            drop_prob = getattr(module, 'drop_prob', None)
            if drop_prob is None:
                drop_prob = getattr(module, 'drop_path_rate', None)
            droppath_layers.append((name, drop_prob))
    if dropout_layers:
        logger.info("Dropout rates in the model:")
        for name, rate in dropout_layers:
            logger.info(f"Dropout layer: {name}, rate: {rate}")
    else:
        logger.info("No nn.Dropout layers found in the model.")
    if droppath_layers:
        logger.info("DropPath rates in the model:")
        for name, rate in droppath_layers:
            logger.info(f"DropPath layer: {name}, drop_prob: {rate}")
    else:
        logger.info("No DropPath layers found in the model.")


def run(args, variant='joint', hydra=None):
    """Run one attack and write the step-5 run records; runtime_report.json is written in `finally`.

    `hydra` ({"config_yaml", "overrides"}) is passed by scripts/run_attack.py and adds config.yaml/config.txt.
    """
    if variant not in ('joint', 'mm'):
        raise ValueError(f"variant must be 'joint' or 'mm', got {variant!r}")
    records = RunRecords(variant, hydra=hydra)
    error = None
    try:
        _run(args, variant, records)
    except BaseException as exc:
        error = exc
        raise
    finally:
        records.finish(error)


def gate_patch_prior(model, config, logger):
    """Ledger B52 (owner 2026-12-10): the patch prior penalises jumps at the victim's PATCH boundaries, so it only applies
    to a victim with a ViT patch embedding. A ResNet image path has none; the pre-fix loop still applied the prior there
    with the name-rule patch size (8 for `mome_resnet18_full`). `patch_prior_vit_only: false` = the pre-fix behaviour
    (LEGACY_PINS). Pure attribute reads; no tensor op, no RNG draw."""
    if (config.get('patch_prior_vit_only', True) and config.get('patch_prior', 0) > 0
            and image_patch_embed(model) is None and has_image_path(model)):
        logger.info(f"[gate] patch prior OFF: the victim has no patch embedding (ResNet image path); patch_prior "
                    f"{config['patch_prior']} -> 0 (ledger B52)")
        config['patch_prior'] = 0
    else:
        logger.info(f"[gate] patch prior {config.get('patch_prior')} (form {config.get('patch_prior_form', 'gradvit')}, "
                    f"vit_only {config.get('patch_prior_vit_only', True)})")


def true_gradient_fingerprint(input_gradient):
    """V4 (prep_experiments): sha256 of the observed true gradient (float32 bytes of every parameter gradient, in
    model.parameters() order, BEFORE any defence) and its l2 norm. Bitwise, so equal only on the same GPU type and
    code; across GPU types compare the norm. Read only: no RNG, the tensors are not modified."""
    import hashlib
    h = hashlib.sha256()
    sq = 0.0
    with torch.no_grad():
        for g in input_gradient:
            t = g.detach().to(torch.float32).contiguous().cpu()
            h.update(t.numpy().tobytes())
            sq += float(t.double().pow(2).sum())
    return h.hexdigest(), sq ** 0.5


def resolve_group_subsets(model, config_m, logger):
    """F6 (prep Phase C): `grp:<group>+...` subsets -> the victim's parameter indices (src/attack/subsets.py). Other
    specs are left as they are. Pure reads of the parameter names; no RNG."""
    from src.attack.subsets import is_group_spec, resolve_subset
    for key in ('indices', 'img_indices', 'txt_indices'):
        spec = config_m.get(key)
        if is_group_spec(spec):
            config_m[key] = resolve_subset(model, spec)
            logger.info(f"[resolve] {key} {spec} -> {len(config_m[key])} parameter tensors (F6)")


def caption_ids_for(config, image_ids):
    """F9 (prep Phase C): the dataset id each attacked caption comes from. The unrelated-pair study reads the caption of
    id + `unrelated_target_offset` (only with num_images 1 on the multimodal client, as the run loop does)."""
    off = config.get('unrelated_target_offset', -1)
    if config['model'] == 'FedCola_IMG_TXT' and config['num_images'] == 1 and off is not None and off > 0:
        return [int(t) + int(off) for t in image_ids]
    return [int(t) for t in image_ids]


def observed_gradient(input_gradient, config, target_id, records, epoch, logger):
    """F7 (prep Phase C): the gradient the attacker observes, after the defence (src/defences/). The attack itself is
    not told (non-adaptive); the true-gradient fingerprint (V4) was taken before this."""
    kind = config.get('defence', 'none')
    if kind == 'none':
        return input_gradient
    legacy = config.get('defense_method')
    if legacy not in (None, 'None', [], ''):
        raise ValueError(f"defence={kind!r} together with the legacy defense_method={legacy!r}; use one")
    from src.defences import apply_defence, noise_seed
    out, info = apply_defence(input_gradient, kind, config.get('defence_strength'), config.get('defence_clip'),
                              seed=noise_seed(config.get('set_seed'), target_id), device=input_gradient[0].device)
    logger.info(f"[defence] {info}")
    records.add_defence(epoch, target_id, info)
    return out


def attach_tracer(rec_machine, config, save_dir, target_id, ground_truth, mean_std, device):
    """F1 (prep Phase C): a Tracer on the reconstructor when `trace_every` > 0 (src/attack/trace.py), else None."""
    every = int(config.get('trace_every', 0) or 0)
    if every <= 0:
        return None
    from src.attack.trace import Tracer
    clip = ((rec_machine.CLIP_model, rec_machine.CLIP_processor) if hasattr(rec_machine, 'CLIP_model') else None)
    gt = ground_truth if config['model'] in ('FedCola_IMG_TXT', 'FedCola_IMG') else None
    rec_machine._tracer = Tracer(os.path.join(save_dir, f'trace_{int(target_id)}.jsonl'), every,
                                 int(config.get('trace_eval_every', 0) or 0), int(target_id), gt, mean_std, device, clip)
    return rec_machine._tracer


def _apply_determinism(config, logger):
    """B33 (Phase 2): flat key `deterministic` (default True) makes GPU runs repeatable where PyTorch can.

    cuDNN benchmark off + cuDNN deterministic, cuBLAS workspace config (must precede the first cuBLAS call; an existing
    CUBLAS_WORKSPACE_CONFIG is kept), math-only scaled-dot-product attention, and
    torch.use_deterministic_algorithms(True, warn_only=True): an op without a deterministic kernel warns instead of
    failing — check main.log for such warnings (GIFD's area resize has its own deterministic form, resize.py).
    False = the pre-fix behaviour (cudnn.benchmark from inversefed.consts.BENCHMARK, set at import).
    """
    if not config.get('deterministic', True):
        logger.info("[determinism] off (deterministic: false) — cudnn.benchmark=%s", torch.backends.cudnn.benchmark)
        return
    # speed_optimizations (2026-12-11): `cublas_workspace_pin: false` leaves cuBLAS on its default workspace. Pinning
    # ':4096:8' cost 15-19 % per step on the laptop (sm_120) with bit-identical metrics and repeatable runs (single
    # stream; docs/reviews/speed_optimizations_PHASE2.md). PyTorch then warns once that cuBLAS may be non-deterministic.
    if config.get('cublas_workspace_pin', True):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    # the flash / memory-efficient attention backward kernels are non-deterministic (PyTorch warns only); the math
    # kernel is deterministic. Found 2026-12-04 by a repeat-run check (captures/phase2/b01_sweep/lam0.1{,_repeat}),
    # together with GIFD's area resize (src/attack/resize.py).
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    logger.info("[determinism] on — cudnn.benchmark=False, cudnn.deterministic=True, deterministic algorithms "
                "(warn_only), math-only SDPA, CUBLAS_WORKSPACE_CONFIG=%s",
                os.environ.get("CUBLAS_WORKSPACE_CONFIG", "<unset: cuBLAS default workspace (cublas_workspace_pin: false)>"))


def _run(args, variant, records):
    """The former `__main__` body of run_joint_mm_rec.py / run_mm_rec.py (see module docstring)."""
    # Parse training strategy (was module level in the entry scripts)
    defs = inversefed.training_strategy('conservative')
    defs.epochs = args.epochs
    # Choose GPU device and print status information:
    current_time = datetime.datetime.now().strftime("%b.%d_%H.%M.%S")
    
    start_time = time.time()
    #read config
    config_path = args.config
    config = load_config(config_path=config_path)

    # change the exp path
    config['exp_name'] = config['exp_name'] + '_num_images_' + str(config['num_images']) + '_defense_'+ str(config['defense_method']) + '_' + current_time
    save_dir = os.path.join(config['output_dir'], config['exp_name'])
    os.makedirs(save_dir, exist_ok=True)
    logger = init_logger(save_dir)
    _apply_determinism(config, logger)                    # B33: before any CUDA / cuBLAS work
    # Log the process ID
    pid = os.getpid()
    logging.info(f"Process ID: {pid}")
    logger.info("output_dir: {}".format(save_dir))


    setup = inversefed.utils.system_startup(args)

    save_experiment_config(config_path, save_dir)
    logger.info(f"Config for this experiment is saved")
    records.start(save_dir, config_path, args)          # step 5: legacy_config.yml, cli_args.json, (config.yaml/txt)
    # Prepare for training
    # Get data:

    loss_fn, trainloader, validloader = inversefed.construct_dataloaders(config['dataset'], defs, data_path=config['data_path'], args=args)

    set_seed = config['set_seed']
    if isinstance(set_seed, int):
        logger.info("Set seed:{}".format(set_seed))
        torch.manual_seed(set_seed)
    
    model, model_seed = inversefed.construct_model(config['model'], num_classes=nclass_dict[config['dataset']], num_channels=3, seed=set_seed, args=args)
    records.note(set_seed=set_seed, model_seed=model_seed)   # step 5: B32 — the victim seed actually used
    model.to(**setup)
    records.note(victim=load_victim_state(model, config, args.model_name, logger))   # F11 (X15): trained victim, if any

    # logger.info("Model loaded: {}".format(model))

    # Step 4: read from the victim; equals the old --model_name substring rule on every current config
    args.patch_size = resolve_patch_size(model, args.model_name, logger)
    gate_patch_prior(model, config, logger)   # B52: no patch prior on a victim without patches (ResNet image path)
    assert_batch_size_one(config, logger, variant)   # F10: a batch > 1 only on the joint batch path
    assert_subsets_nonempty(model, config, variant, logger)

    # try:
    #     log_model_dropout_rates(model, logger)
    # except Exception as e:
    #     logger.error(f"Error logging dropout rates: {e}")

    bert_embedding = None
    if hasattr(model, 'embeddings'):
        for emb in model.embeddings:
            # Find the text embedding module
            if hasattr(emb, 'text_embeddings'):
                bert_embedding = copy.deepcopy(emb.text_embeddings)
                break

    if bert_embedding is not None:
        logger.info("BERT model loaded for text embedding: {}".format(bert_embedding))
        
        bert_tokenizer = BertTokenizer.from_pretrained(
            'bert-base-uncased', do_lower_case="uncased" in 'bert_base_uncased'
        )

        data_holder = DataHolder()

        cls_token_embedding = bert_embedding(torch.tensor([[bert_tokenizer.convert_tokens_to_ids(bert_tokenizer.cls_token)]], device=setup['device']))[0]
        pad_token_embedding = bert_embedding(torch.tensor([[bert_tokenizer.convert_tokens_to_ids(bert_tokenizer.pad_token)]], device=setup['device']))[0]

        data_holder.set('cls_token_embedding', cls_token_embedding)
        data_holder.set('pad_token_embedding', pad_token_embedding)
        data_holder.set('bert_tokenizer', bert_tokenizer)
        data_holder.set('bert_embedding', bert_embedding)
    else:
        data_holder = DataHolder()
        logger.info("No BERT model found, using default model.")



    if config['dataset'].startswith('FFHQ') or config['dataset'].endswith('FFHQ'):
        dm = torch.as_tensor(getattr(inversefed.consts, f'cifar10_mean'), **setup)[:, None, None]
        ds = torch.as_tensor(getattr(inversefed.consts, f'cifar10_std'), **setup)[:, None, None]
    else:
        dataset = config['dataset']
        dm = torch.as_tensor(getattr(inversefed.consts, f'{dataset.lower()}_mean'), **setup)[:, None, None]
        ds = torch.as_tensor(getattr(inversefed.consts, f'{dataset.lower()}_std'), **setup)[:, None, None]
    # B02 (Phase 2): denormalise exactly as the victim's loader normalised (flat key `norm_from_victim`, default true;
    # false = the consts above, which hold ImageNet stats for COCO / Flickr30k although the victim uses 0.5 / 0.5).
    if config.get('norm_from_victim', True):
        found = victim_norm_stats(validloader.dataset)
        if found is None:
            logger.warning(f"[resolve] WARNING: no image transform on the target dataset; keeping consts "
                           f"mean={dm.flatten().tolist()} std={ds.flatten().tolist()}")
        else:
            v_mean, v_std, where = found
            if v_mean != dm.flatten().tolist() or v_std != ds.flatten().tolist():
                logger.info(f"[resolve] image norm differs from consts ({dm.flatten().tolist()} / "
                            f"{ds.flatten().tolist()}) — using the victim's (B02)")
            dm = torch.as_tensor(v_mean, **setup)[:, None, None]
            ds = torch.as_tensor(v_std, **setup)[:, None, None]
            logger.info(f"[resolve] image norm mean={v_mean} std={v_std} (from {where})")
    else:
        logger.info(f"[resolve] image norm from consts (norm_from_victim: false): mean={dm.flatten().tolist()} "
                    f"std={ds.flatten().tolist()}")

    # optimizer, scheduler = inversefed.training.set_optimizer(model, defs)
    optimizer = torch.optim.SGD(model.parameters(), lr=defs.lr, momentum=0.9,
                                    weight_decay=defs.weight_decay)
    logger.info(f"Optimizer: {optimizer}")

    
    
    # train the model and save the model checkpoint at each epoch
    for epoch in range(config['train_epochs']):
        # add the epoch folder
        save_dir = os.path.join(config['output_dir'], config['exp_name'], f'epoch_{epoch}')
        os.makedirs(save_dir, exist_ok=True)
        logger.info(f"Epoch {epoch} started,saved at {save_dir}")
        data_holder.set('save_dir', save_dir)

        # model = nn.DataParallel(model)
        model.eval()

        if config['optim'] == 'GAN_based':
            config_m = dict(cost_fn=config['cost_fn'],
                        indices=config['indices'],
                        weights=config['weights'],
                        lr=config['lr'] if config['lr'] is not None else 0.1,
                        optim='adam',
                        restarts=config['restarts'],
                        max_iterations=config['max_iterations'],
                        total_variation=config['total_variation'],
                        bn_stat=config['bn_stat'],
                        image_norm=config['image_norm'],
                        z_norm= args.z_norm,
                        group_lazy=config['group_lazy'],
                        init=config['init'],
                        lr_decay=True,
                        dataset=config['dataset'],
                        #params for inter optim
                        ckpt= config['ckpt'],
                        gifd = config['gifd'],
                        steps =  config['steps'],
                        lr_io =  config['lr_io'],
                        start_layer = config['start_layer'],
                        end_layer = config['end_layer'],  
                        do_project_gen_out = config['do_project_gen_out'],
                        do_project_noises = config['do_project_noises'],
                        do_project_latent = config['do_project_latent'],
                        max_radius_gen_out = config['max_radius_gen_out'],
                        max_radius_noises = config['max_radius_noises'],
                        max_radius_latent = config['max_radius_latent'],
                        #defense
                        defense_method = config['defense_method'],
                        defense_setting = config['defense_setting'],

                                                    
                        generative_model=config['generative_model'],
                        gen_dataset=config['gen_dataset'],
                        giml='',
                        gias= config['gias'],
                        ggl = config['ggl'],
                        cma_budget = config['cma_budget'],
                        num_sample = config['num_sample'],
                        KLD = config['KLD'],
                        patch_prior=config['patch_prior'],
                        CLIP_loss=config['CLIP_loss'],
                        patch_size=args.patch_size,
                        gias_lr=config['gias_lr'],
                        gias_iterations=config['gias_iterations'],
                        model=config['model'],
                        save_intermediate_at_img=config['save_intermediate_at_img'],
                        save_intermediate_at_txt=config['save_intermediate_at_txt'],
                        stop_at_text_perf_match=config['stop_at_text_perf_match'],
                        init_ys=config['init_ys'],
                        )
        elif config['optim'] == 'GAN_free':
            config_m = dict(cost_fn=config['cost_fn'],
                        indices=config['indices'],
                        weights=config['weights'],
                        lr=config['lr'] if config['lr'] is not None else 0.1,
                        optim='adam',
                        restarts=config['restarts'],
                        max_iterations=config['max_iterations'],
                        total_variation=config['total_variation'],
                        bn_stat=config['bn_stat'],
                        patch_prior=config['patch_prior'],
                        patch_size=args.patch_size,
                        CLIP_loss=config['CLIP_loss'],
                        image_norm=config['image_norm'],
                        z_norm=args.z_norm,
                        group_lazy=config['group_lazy'],
                        init=config['init'],
                        init_text=config['init_text'],
                        lr_decay=True,
                        dataset=config['dataset'],
                        geiping=config['geiping'],
                        yin=config['yin'],
                        generative_model='',
                        gen_dataset='',
                        giml=False,
                        gias=False,
                        gias_lr=0.0,
                        gias_iterations=0,
                        model=config['model'],
                        save_intermediate_at_img=config['save_intermediate_at_img'],
                        save_intermediate_at_txt=config['save_intermediate_at_txt'],
                        stop_at_text_perf_match=config['stop_at_text_perf_match'],
                        init_ys=config['init_ys'],
                        )
        elif config['optim'] == 'joint' and variant == 'joint':  # absent in run_mm_rec.py
            config_m = dict(cost_fn=config['cost_fn'],
                    indices=config['indices'],
                    weights=config['weights'],
                    lr=config['lr'] if config['lr'] is not None else 0.1,
                    optim='adam',
                    restarts=config['restarts'],
                    max_iterations=config['max_iterations'],
                    total_variation=config['total_variation'],
                    bn_stat=config['bn_stat'],
                    patch_prior=config['patch_prior'],
                    patch_size=args.patch_size,
                    CLIP_loss=config['CLIP_loss'],
                    CLIP_fused_loss=config['CLIP_fused_loss'],
                    CLIP_convergence_threshold=config['CLIP_convergence_threshold'],
                    CLIP_confidence_loss=config['CLIP_confidence_loss'],
                    CLIP_confidence_schedule=config['CLIP_confidence_schedule'],
                    CLIP_confidence_alpha=config['CLIP_confidence_alpha'],
                    CLIP_conf_shed_decay=config.get('CLIP_conf_shed_decay', 'exponential'),
                    CLIP_confidence_bell_k=config.get('CLIP_confidence_bell_k', 4.0),
                    CLIP_confidence_temp=config['CLIP_confidence_temp'],
                    image_norm=config['image_norm'],
                    z_norm=args.z_norm,
                    group_lazy=config['group_lazy'],
                    init=config['init'],
                    init_text=config['init_text'],
                    lr_decay=True,
                    dataset=config['dataset'],
                    geiping=config['geiping'],
                    yin=config['yin'],
                    #params for inter optim
                    ckpt= config['ckpt'],
                    gifd = config['gifd'],
                    steps =  config['steps'],
                    lr_io =  config['lr_io'],
                    start_layer = config['start_layer'],
                    end_layer = config['end_layer'],  
                    do_project_gen_out = config['do_project_gen_out'],
                    do_project_noises = config['do_project_noises'],
                    do_project_latent = config['do_project_latent'],
                    max_radius_gen_out = config['max_radius_gen_out'],
                    max_radius_noises = config['max_radius_noises'],
                    max_radius_latent = config['max_radius_latent'],
                    #defense
                    defense_method = config['defense_method'],
                    defense_setting = config['defense_setting'],
                    generative_model=config['generative_model'],
                    gen_dataset=config['gen_dataset'],
                    giml=False,
                    gias=config['gias'],
                    ggl = config['ggl'],
                    gias_lr=0.0,
                    cma_budget = config['cma_budget'],
                    num_sample = config['num_sample'],
                    KLD = config['KLD'],
                    gias_iterations=0,
                    model=config['model'],
                    save_intermediate_at_img=config['save_intermediate_at_img'],
                    save_intermediate_at_txt=config['save_intermediate_at_txt'],
                    stop_at_text_perf_match=config['stop_at_text_perf_match'],
                    img_lr=config['img_lr'],
                    txt_lr=config['txt_lr'],
                    img_recon_method=config['img_recon_method'],
                    txt_recon_method=config['txt_recon_method'],
                    img_max_iterations=config['img_max_iterations'],
                    txt_max_iterations=config['txt_max_iterations'],
                    img_indices=config['img_indices'],
                    txt_indices=config['txt_indices'],
                    img_convergence_threshold=config['img_convergence_threshold'],
                    txt_convergence_threshold=config['txt_convergence_threshold'],
                    init_ys=config['init_ys'],
                    )

        # B36 (Phase 2): config_m is a hand-written whitelist; a reconstructor key the flat config sets but the branch
        # above does not list used to be dropped silently (the reconstructor then backfilled its default). Pass every
        # such key through; the whitelist's own (deliberate) values are kept.
        for key in inversefed.reconstruction_algorithms.DEFAULT_CONFIG:
            if key in config and key not in config_m:
                config_m[key] = config[key]
        resolve_group_subsets(model, config_m, logger)   # F6 (prep Phase C): grp:<groups> -> parameter indices

        G = None
        if args.checkpoint_path:
            with open(args.checkpoint_path, 'rb') as f:
                G, _ = pickle.load(f)
                G = G.requires_grad_(True).to(setup['device'])

        config_to_save = dict(config)  # Make a shallow copy
        config_to_save.pop('cls_token_embedding', None)
        config_to_save.pop('pad_token_embedding', None)
        #Save the config file first
        inversefed.utils.save_to_table(os.path.join(config['output_dir'], config['exp_name']), name='configs', dryrun=args.dryrun, **config_to_save)
        target_id = config['target_id']
        target_id_increment = config['target_id_increment']
        iter_dryrun = False

        for i in range(config['num_exp']): 

            # indicator dictionary
            psnrs = {}
            lpips_sc ={}
            lpips_sc_a = {}
            ssim = {}
            mse_i = {}

            target_id = config['target_id'] + i * target_id_increment

            tid_list = []

            print(f"Dataset size: {len(validloader.dataset)}")
            print(f"Attempting to access index: {target_id}")

            if config['num_images'] == 1:
                ground_truth, labels = validloader.dataset[target_id]
                # Unrelated input pair experiment
                if config['model'] == 'FedCola_IMG_TXT' and config['unrelated_target_offset'] > 0:
                    unrelated_gt, labels = validloader.dataset[target_id + config['unrelated_target_offset']]
                ground_truth = ground_truth.unsqueeze(0).to(**setup)
                if config['model'] == 'FedCola_TXT':
                    ground_truth = ground_truth.long()
                if config['model'] == 'FedCola_IMG_TXT':
                    labels = labels.unsqueeze(0).to(**setup)
                    labels = labels.long()
                else:
                    labels =  torch.as_tensor((labels,), device=setup['device'])
                target_id_ = target_id + 1
                logger.info(f"loaded img {target_id_ - 1}")
                tid_list.append(target_id_ - 1)
            else:
                ground_truth, labels = [], []
                target_id_ = target_id
                while len(labels) < config['num_images']:
                    loaded_id = target_id_                   # B35: record the index read, not (next index - 1)
                    img, label = validloader.dataset[loaded_id]
                    target_id_ += config['target_id_increment']
                    label_in_device = label.to(setup['device']) if torch.is_tensor(label) else torch.tensor(label, device=setup['device'])
                    if config['model'] == 'FedCola_IMG_TXT' or (label_in_device not in labels):
                        logger.info("loaded img %d" % loaded_id)
                        labels.append(label_in_device)
                        ground_truth.append(img.to(**setup))
                        tid_list.append(loaded_id)

                ground_truth = torch.stack(ground_truth)

                if config['model'] == 'FedCola_TXT':
                    ground_truth = ground_truth.long()
                if config['model'] == 'FedCola_IMG_TXT':
                    labels = torch.stack(labels)
                    labels = labels.long()
                else:
                    labels = torch.cat(labels)

            caption_ids = caption_ids_for(config, tid_list)   # F9 (prep Phase C): unrelated pairs read id + offset
            records.add_targets(epoch, i, tid_list, caption_ids=caption_ids)   # step 5: target_selection.json

            if config['model'] == 'FedCola_IMG_TXT':
                input_shape = (3, ground_truth.shape[-2], ground_truth.shape[-1])
                logger.info("Input shape for FedCola_IMG_TXT: {}".format(input_shape))
            elif config['model'] == 'FedCola_IMG':
                input_shape = (3, ground_truth.shape[-2], ground_truth.shape[-1])
                logger.info("Input shape for FedCola_IMG: {}".format(input_shape))
            elif config['model'] == 'FedCola_TXT':
                input_shape = (ground_truth.shape[-2], ground_truth.shape[-1])
                logger.info("Input shape for FedCola_TXT: {}".format(input_shape))
            else:
                input_shape = (3, ground_truth.shape[2], ground_truth.shape[3])
                logger.info("Input shape: {}".format(input_shape))

            # Run reconstruction
            if config['bn_stat'] > 0:
                bn_layers = []
                for module in model.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        bn_layers.append(inversefed.BNStatisticsHook(module))

            # store ground truth text to be used in mm reconstruction
            # to see impact of perfect text reconstruction
            # and to calculate text metrics : length detection and perfect match halt
            if config['model'] == 'FedCola_IMG_TXT' and config['init_text'] != 'ground_truth':
                data_holder.set('ground_truth_text', labels)
            elif config['model'] == 'FedCola_TXT':
                #todo check if labels is tensor or list of tensors
                data_holder.set('ground_truth_text', ground_truth)

            if args.accumulation == 0:
                logger.info("Ground truth's size:{}".format(ground_truth[0].shape))
                logger.info("Ground truth's size RAW:{}".format(ground_truth.shape))
                if 'FedCola' in config['model']:
                    if config['model'] == 'FedCola_IMG_TXT':
                        outputs_for_rec = model([ground_truth, labels], feat_out=True)
                    elif config['model'] == 'FedCola_IMG':
                        outputs_for_rec = model([ground_truth,None])[0]
                    elif config['model'] == 'FedCola_TXT':
                        outputs_for_rec = model([None, ground_truth])[1]
                else:
                    outputs_for_rec = model(ground_truth)
                if config['model'] == 'FedCola_IMG_TXT':
                    target_loss = loss_fn(*outputs_for_rec, torch.tensor([1.0]).to(**setup))
                else:
                    target_loss, _, _ = loss_fn(outputs_for_rec, labels)
                if variant == 'joint':
                    input_gradient = torch.autograd.grad(target_loss, model.parameters(), allow_unused=True)
                    # Replace None gradients with zero tensors (from unused parameters in full_resnet mode)
                    input_gradient = [g if g is not None else torch.zeros_like(p) for g, p in zip(input_gradient, model.parameters())]
                else:  # run_mm_rec.py
                    input_gradient = torch.autograd.grad(target_loss, model.parameters())

                records.add_true_gradient(epoch, target_id, *true_gradient_fingerprint(input_gradient))   # V4
                if config.get('true_gradient_only', False):   # F7 calibration probe: the fingerprint / norm only
                    logger.info(f'[probe] true_gradient_only: target {target_id} recorded, no attack')
                    best_noise_loss = target_loss   # read after the target loop (noise-gradient-norm table)
                    continue
                input_gradient = observed_gradient(input_gradient, config, target_id, records, epoch, logger)   # F7

                # compute the input_gradient norm
                if variant == 'joint':
                    input_gradient_norm = torch.norm(torch.cat([g.view(-1) for g in input_gradient if not g.eq(0).all()]), p=2)
                else:  # run_mm_rec.py
                    input_gradient_norm = torch.norm(torch.cat([g.view(-1) for g in input_gradient]), p=2)
                # move the input_gradient norm to the cpu
                input_gradient_tmp = input_gradient_norm.cpu().detach().numpy()

                logger.info(f"Input gradient norm: {input_gradient_norm}")
                logger.info(f"Target loss: {target_loss.item()}")

                # save the input_gradient norm and the target_loss to a csv file, use the save to table function, only save the input_gradient norm and the target_loss
                inversefed.utils.save_to_table(os.path.join(save_dir), name=f'{epoch}_epoch_input_gradient_norm', dryrun=args.dryrun, input_gradient_norm=input_gradient_tmp, target_loss=target_loss.item(), target_id=target_id, seed=model_seed)

                best_noise_loss = target_loss

                bn_prior = []
                if config['bn_stat'] > 0:
                    for idx, mod in enumerate(bn_layers):
                        mean_var = mod.mean_var[0].detach(), mod.mean_var[1].detach()
                        bn_prior.append(mean_var)

                #apply defense strategy
                if config['defense_method'] is None:
                    logger.info('No defense applied.')
                    d_param = config['defense_setting']
                else:
                    if config['defense_method'] == 'noise':
                        d_param = 0.01 if config['defense_setting']['noise'] is None else config['defense_setting']['noise']
                        input_gradient = defense.additive_noise(model, input_gradient, save_dir, std=d_param)
                        overhead_end_time = time.time()
                    if config['defense_method'] == 'clipping':
                        d_param = 4 if  config['defense_setting']['clipping'] is None else config['defense_setting']['clipping']
                        input_gradient = defense.gradient_clipping(input_gradient, bound=d_param)
                    if config['defense_method'] == 'compression':
                        d_param = 20 if  config['defense_setting']['compression'] is None else config['defense_setting']['compression']
                        input_gradient = defense.gradient_compression(input_gradient, percentage=d_param)
                    if config['defense_method'] == 'representation':
                        d_param = 10 if config['defense_setting']['representation'] is None else config['defense_setting']['representation']
                        input_gradient = defense.perturb_representation(input_gradient, model, ground_truth, pruning_rate=d_param)
                    if config['defense_method'] == 'orthogonal' and epoch in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
                        logger.info('Orthogonal applied in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].')
                        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9,
                                    weight_decay=defs.weight_decay)
                        d_param = 1e-4 if config['defense_setting']['orthogonal'] is None else config['defense_setting']['orthogonal']
                        input_gradient, best_noise_loss = defense.orthogonal_gradient(input_gradient, model, ground_truth, labels, trials=config['our_num_tries'], epsilon=d_param, best_loss = target_loss)
                    elif config['defense_method'] == 'orthogonal' and epoch not in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
                        optimizer = torch.optim.SGD(model.parameters(), lr=defs.lr, momentum=0.9,
                                    weight_decay=defs.weight_decay)
                        logger.info('Orthogonal applied in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], no defense applied later.')

                if variant == 'joint':
                    rec_machine = inversefed.MultimodalJointGradientReconstructor(model, setup['device'], (dm, ds), config_m, num_images=config['num_images'], bn_prior=bn_prior, G=G)
                else:  # run_mm_rec.py
                    rec_machine = inversefed.GradientReconstructor(model, setup['device'], (dm, ds), config_m, num_images=config['num_images'], bn_prior=bn_prior, G=G)

                if G is None:
                    G = rec_machine.G
                assert_generator_geometry(rec_machine.G, config, logger)

                if variant != 'joint':  # run_mm_rec.py only
                    if config['model'] == 'FedCola_IMG_TXT':
                        labels_to_support = None
                        logger.info("Reconstructing FedCola_IMG_TXT : Labels set to None")
                    else:
                        labels_to_support = labels
                        logger.info("Real labels:{}".format(labels))

                # Step 4: (seq_len, embed_dim) from the victim; equals the old dataset-name rule on every current config
                txt_shape = resolve_txt_shape(model, args.seq_len, config['dataset'], logger)
                assert_victim_input_size(model, input_shape, logger)

                tracer = attach_tracer(rec_machine, config, save_dir, tid_list[0], ground_truth, (dm, ds), setup['device'])   # F1
                try:
                    result = rec_machine.reconstruct(input_gradient, None if variant == 'joint' else labels_to_support, img_shape=input_shape, dryrun=iter_dryrun, txt_shape=txt_shape)
                finally:
                    if tracer is not None:
                        tracer.close()
                        logger.info(f'[trace] {tracer.lines} lines -> {tracer.path}')
                if iter_dryrun:
                    continue
                if getattr(rec_machine, 'early_stop_report', None):   # B38: steps run, convergence / plateau steps
                    with open(os.path.join(save_dir, f'early_stop_{int(tid_list[0])}.json'), 'w') as f:
                        json.dump(rec_machine.early_stop_report, f)
                if getattr(rec_machine, 'class_init_report', None):   # BigGAN class: screening + frozen class
                    with open(os.path.join(save_dir, f'class_init_{int(tid_list[0])}.json'), 'w') as f:
                        json.dump(rec_machine.class_init_report, f)
            else:
                local_gradient_steps = args.accumulation
                local_lr = args.local_lr
                batch_size = args.batch_size
                input_parameters = inversefed.reconstruction_algorithms.loss_steps(model, ground_truth,
                                                                                labels,
                                                                                lr=local_lr,
                                                                                local_steps=local_gradient_steps, use_updates=True, batch_size=batch_size,
                                                                                config=config_m
                                                                                )
                input_parameters = [p.detach() for p in input_parameters]

                rec_machine = inversefed.FedAvgReconstructor(model, (dm, ds), local_gradient_steps,
                                                            local_lr, config_m,
                                                            num_images=config['num_images'], use_updates=True,
                                                            batch_size=batch_size)
                if G is None:
                    if rec_machine.generative_model_name in ['stylegan2']:
                        G = rec_machine.G_synthesis
                    else:
                        G = rec_machine.G
                
                if config['model'] == 'FedCola_IMG_TXT':
                    labels_to_support = None
                    logger.info("Reconstructing FedCola_IMG_TXT : Labels set to None")
                else:
                    labels_to_support = labels
                    logger.info("Real labels:{}".format(labels))

                txt_shape = resolve_txt_shape(model, args.seq_len, config['dataset'], logger)

                result = rec_machine.reconstruct(input_parameters, labels_to_support, img_shape=input_shape, dryrun=args.dryrun, txt_shape=txt_shape)

            #lpips
            lpips_loss = lpips.LPIPS(net='vgg', spatial=False).to(**setup)
            lpips_loss_a = lpips.LPIPS(net='alex', spatial=False).to(**setup)

            #Record the best layer if GIFD is applied
            Best_layer_num = -1
            text_metrics_mode = config.get('text_metrics', 'clean')   # B16 (src/pipeline/text_metrics.py)
            text_entry_cols = [{} for _ in range(config['num_images'])]   # B16: per result entry, per image
            batch_records = {}   # F10 (batch > 1): per result entry, the GT matching and per-image metrics
            logger.info("Results obtained: {}".format(result.shape if isinstance(result, torch.Tensor) else len(result)))
            for idx, item in enumerate(result):
                # Compute stats and save to a table:
                file_name = item[0]
                output = item[1]
                stats = item[2]
                label_best = item[3]

                if file_name == "Best_layer_num":
                    Best_layer_num = int(output) 
                    continue
                    
                if output is None :  #some layers were skiped 
                    test_psnr = -1
                    lpips_score = -1
                    lpips_score_a = -1
                    ssim_score = -1
                    test_mse = -1
                    feat_mse = -1
                elif output.shape[-1] != ground_truth.shape[-1]:
                    test_psnr = -1
                    lpips_score = -1
                    lpips_score_a = -1
                    ssim_score = -1
                    test_mse = -1
                    feat_mse = -1
                    output_den = torch.clamp(output * ds + dm, 0, 1)
                else:
                    if config['num_images'] > 1 and config['model'] == 'FedCola_IMG_TXT':   # F10: pairs -> their GT
                        perm, match_cost = match_to_ground_truth(torch.clamp(output * ds + dm, 0, 1),
                                                                 torch.clamp(ground_truth * ds + dm, 0, 1), lpips_loss)
                        output = output[perm]
                        if label_best is not None:
                            label_best = label_best[perm]   # the caption travels with its image
                        batch_records[file_name] = {"perm": perm, "lpips_cost": match_cost}
                    if config['model'] != 'FedCola_TXT':
                        output_den = torch.clamp(output * ds + dm, 0, 1)
                    ground_truth_den = torch.clamp(ground_truth * ds + dm, 0, 1)
                    # logger.info("output's dimension:{} ground_truth's dimension:{}".format(output.shape, ground_truth.shape))
                    if 'FedCola' in config['model']:
                        if config['model'] == 'FedCola_IMG_TXT':
                            reconstructed_output_feat = model([output, labels], feat_out=True)
                            reconstructed_output_feat = reconstructed_output_feat[0] # TEMP TODO fix for text
                            reconstructed_ground_truth_feat = model([ground_truth, labels], feat_out=True)
                            reconstructed_ground_truth_feat = reconstructed_ground_truth_feat[0] # TEMP TODO fix for text
                        elif config['model'] == 'FedCola_IMG':
                            reconstructed_output_feat = model([output,None])[0]
                            reconstructed_ground_truth_feat = model([ground_truth,None])[0]
                        elif config['model'] == 'FedCola_TXT':
                            reconstructed_output_feat = model([None, output])[1]
                            reconstructed_ground_truth_feat = model([None, ground_truth])[1]
                    else:
                        reconstructed_output_feat = model(output)
                        reconstructed_ground_truth_feat = model(ground_truth)
                    feat_mse = (reconstructed_output_feat - reconstructed_ground_truth_feat).pow(2).mean().item()
                    if config.get('metrics_pixel_space', True):   # B03 (Phase 2): every metric on [0, 1] images
                        test_mse, test_psnr, ssim_score, lpips_score, lpips_score_a = image_metrics(
                            output_den, ground_truth_den, lpips_loss, lpips_loss_a)
                        logger.info("output_den's dimension:{}".format(output_den.shape))
                    else:                                          # legacy: SSIM / LPIPS on normalised tensors
                        test_mse = (output_den - ground_truth_den).pow(2).mean().item()
                        ssim_score, _ = inversefed.metrics.ssim_batch(output, ground_truth)
                        with torch.no_grad():
                            lpips_score = lpips_loss(output, ground_truth).squeeze().mean().item()
                            lpips_score_a = lpips_loss_a(output, ground_truth).squeeze().mean().item()
                        logger.info("output_den's dimension:{}".format(output_den.shape))
                        test_psnr = inversefed.metrics.psnr(output_den, ground_truth_den, factor=1)
                    logger.info(f"Rec. loss: {stats['opt']:2.4f} | MSE: {test_mse:2.4f} | LPIPS(VGG): {lpips_score:2.4f} | LPIPS(ALEX): {lpips_score_a:2.4f} | SSIM: {ssim_score:2.4f} | PSNR: {test_psnr:4.2f} | FMSE: {feat_mse:2.4e} | ")
                    if file_name in batch_records:   # F10: the metrics of each matched pair
                        batch_records[file_name]["per_image"] = per_image_metrics(output_den, ground_truth_den, tid_list,
                                                                                  lpips_loss, lpips_loss_a)

                ouput_dir = os.path.join(save_dir, file_name)
                
                psnrs[file_name +'_psnr'] = test_psnr
                lpips_sc[file_name +'_lpips(vgg)'] = lpips_score
                lpips_sc_a[file_name +'_lpips(alex)'] = lpips_score_a
                ssim[file_name +'_ssim'] = ssim_score
                mse_i[file_name + '_mse_i'] = test_mse

                os.makedirs(os.path.join(ouput_dir), exist_ok=True)

                exp_name = config['exp_name']
                inversefed.utils.save_to_table(os.path.join(ouput_dir), name=f'{exp_name}', dryrun=args.dryrun,
                                            rec_loss=stats["opt"],
                                            psnr=test_psnr,
                                            LPIPS_VGG=lpips_score,
                                            LPIPS_ALEX=lpips_score_a,
                                            ssim=ssim_score,
                                            test_mse=test_mse,
                                            feat_mse=feat_mse,

                                            target_id=target_id,
                                            seed=model_seed
                                            )


                # Save the resulting image
                if args.save_image and output is not None:
                    if config['model'] == 'FedCola_IMG' or config['model'] == 'FedCola_IMG_TXT':
                        # Same as Default - Save the image
                        for j in range(config['num_images']):
                            torchvision.utils.save_image(output_den[j:j + 1, ...], os.path.join(ouput_dir, f'{tid_list[j]}_gen.png'))

                    if config['model'] == 'FedCola_TXT' or (config['model'] == 'FedCola_IMG_TXT' and config['init_text'] != 'ground_truth'):
                        # Save the text after deembedding
                        recon_sentence_list = []
                        recon_tokens_list = []   # B16: the tokens, for the caption-only metrics
                        for j in range(config['num_images']):
                            recon_sentence_embedding_seq = output_den[j, ...] if config['model'] == 'FedCola_TXT' else label_best[j, ...]
                            # convert to text
                            recon_sentence, tokens = de_embed_text(recon_sentence_embedding_seq, bert_embedding=bert_embedding, tokenizer=bert_tokenizer)
                            logger.info(f'Final Recon Sentence : {recon_sentence}')
                            logger.info(f'Final Recon Tokens : {tokens}')
                            recon_sentence_list.append(recon_sentence)
                            recon_tokens_list.append(tokens)
                            with open(os.path.join(ouput_dir, f'{tid_list[j]}_gen.txt'), 'w') as f:
                                f.write(recon_sentence)
                            if text_metrics_mode == 'clean':   # B16: every result entry gets its own text metrics
                                gt_ids = (ground_truth if config['model'] == 'FedCola_TXT' else labels)[j].tolist()
                                entry_scores = text_metrics.score(text_metrics.caption(tokens, bert_tokenizer),
                                                                  text_metrics.caption(gt_ids, bert_tokenizer))
                                text_entry_cols[j].update(text_metrics.entry_columns(file_name, entry_scores))

                    else:
                        # Default - Save the image
                        for j in range(config['num_images']):
                            torchvision.utils.save_image(output_den[j:j + 1, ...], os.path.join(ouput_dir, f'{tid_list[j]}_gen.png'))

                # B35: no `target_id = target_id_` here — it ran inside this per-layer loop, so every table after the
                # first recorded the next experiment's id. All tables record tid_list[0] (the first id of the batch);
                # target_selection.json holds the full list.

            if batch_records:   # F10: read by scripts/exp/run_one.py (result.json `per_image`)
                with open(os.path.join(save_dir, f'batch_match_{int(tid_list[0])}.json'), 'w') as f:
                    json.dump({"target_ids": [int(t) for t in tid_list], "entries": batch_records}, f)
            if Best_layer_num >= 0:
                inversefed.utils.save_to_table(os.path.join(save_dir), name='Metrics', dryrun=args.dryrun, target_id=int(tid_list[0]), Best_layer_num=Best_layer_num ,**psnrs, **lpips_sc, **lpips_sc_a, **ssim, **mse_i)
            else:
                inversefed.utils.save_to_table(os.path.join(save_dir), name='Metrics', dryrun=args.dryrun, target_id=int(tid_list[0]), **psnrs, **lpips_sc, **lpips_sc_a, **ssim, **mse_i)
                

            for j in range(config['num_images']):
                # TODO Save the ground truth txt
                if config['model'] == 'FedCola_IMG' or config['model'] == 'FedCola_IMG_TXT':
                    torchvision.utils.save_image(ground_truth_den[j:j + 1, ...], os.path.join(save_dir, f'{tid_list[j]}_gt.png'))

                if config['model'] == 'FedCola_TXT' or (config['model'] == 'FedCola_IMG_TXT' and config['init_text'] != 'ground_truth'):
                    # Save the text after deembedding
                    sentence_token_ids = ground_truth[j:j + 1, ...] if config['model'] == 'FedCola_TXT' else labels[j:j + 1, ...]
                    # convert to text
                    sentence = bert_tokenizer.convert_ids_to_tokens(sentence_token_ids.squeeze().tolist())
                    print("Ground truth tokens:", sentence)
                    sentence = bert_tokenizer.convert_tokens_to_string(sentence)
                    print("Ground truth sentence:", sentence)
                    with open(os.path.join(save_dir, f'{tid_list[j]}_gt.txt'), 'w') as f:
                        f.write(sentence)

                    # calculate BLEU and ROGUE scores
                    bleu_scorer, rouge_scorer = text_metrics.scorers()   # B16: loaded once per process

                    if text_metrics_mode == 'clean':   # B16: the last entry's caption vs the ground-truth caption
                        scores = text_metrics.score(text_metrics.caption(recon_tokens_list[j], bert_tokenizer),
                                                    text_metrics.caption(sentence_token_ids.squeeze(0).tolist(), bert_tokenizer))
                        bleu_result = {k: scores[k] for k in scores if not k.startswith('rouge')}
                        rouge_result = {k: scores[k] for k in scores if k.startswith('rouge')}
                    else:                              # legacy: raw strings incl. [CLS] / [SEP] / [PAD]
                        bleu_result = bleu_scorer.compute(predictions=recon_sentence_list, references=[sentence])
                        rouge_result = rouge_scorer.compute(predictions=recon_sentence_list, references=[sentence])
                    label_convergence_metrics = data_holder.get('label_convergence_metrics', default={})

                    print("BLEU score:", bleu_result)
                    print("ROUGE score:", rouge_result)
                    print("Label convergence metrics:", label_convergence_metrics)

                    if label_convergence_metrics == {}:
                        inversefed.utils.save_to_table(os.path.join(save_dir), name=f'Metrics_Text', dryrun=args.dryrun, target_id=int(tid_list[j]), **bleu_result, **rouge_result, **text_entry_cols[j])
                    else:
                        inversefed.utils.save_to_table(os.path.join(save_dir), name=f'Metrics_Text', dryrun=args.dryrun, target_id=int(tid_list[j]), **bleu_result, **rouge_result, **label_convergence_metrics[j], **text_entry_cols[j])
                else:
                    torchvision.utils.save_image(ground_truth_den[j:j + 1, ...], os.path.join(save_dir, f'{tid_list[j]}_gt.png'))
            #one row represents psnrs of a batch
        
        skip_update_for_attack_sample = True
        if skip_update_for_attack_sample:
            logger.info("Skipping model update for attack sample.")
        else:
            learning_rate = 0.001
            # after inversion, we need to update the model with input_gradient
            with torch.no_grad():
                for param, best_grad in zip(model.parameters(), input_gradient):
                    param.data -= best_grad * learning_rate
                logger.info("Model updated with best gradient.")

        noisy_input_gradient_norm = torch.norm(torch.stack([g.norm() for g in input_gradient]), 2)
        logger.info('Best noise gradient L2 norm: {}'.format(noisy_input_gradient_norm))
        inversefed.utils.save_to_table(os.path.join(save_dir), name=f'{epoch}_epoch_noise_gradient_norm', dryrun=args.dryrun, noisy_input_gradient_norm=str(noisy_input_gradient_norm.item()), best_noise_loss=best_noise_loss.item(), target_id=target_id, seed=model_seed)

        # load saved model for the epoch if provided to save time, no need to train
        if config['use_saved_models'] == True:
            model_load_dir = config['model_load_dir']
            if config['model'] == 'FedCola_IMG_TXT':
                modality = 'img_txt'
            elif config['model'] == 'FedCola_IMG':
                modality = 'img'
            elif config['model'] == 'FedCola_TXT':
                modality = 'txt'
            model.load_state_dict(torch.load(os.path.join(model_load_dir, f"epoch_{epoch}", f"model_epoch_{modality}_{epoch}.pt")))
        # skip training the model
        elif config['skip_model_training']:
            logger.info("Skipping model training as per configuration.")
        else:
            # simulate FL training, train the model with more instances, then evaluate the model
            model.train()
            logger.info(f"Model name: {config['model']}")
            for i, (inputs, targets) in enumerate(trainloader):
                logger.info(f"Epoch {epoch} batch {i} started")
                optimizer.zero_grad()
                inputs = inputs.to(**setup)
                targets = targets.to(**setup)
                if config['model'] == 'FedCola_TXT':
                    inputs = inputs.long()
                if config['model'] == 'FedCola_IMG_TXT':
                    targets = targets.long()
                targets = targets.long()
                if 'FedCola' in config['model']:
                    if config['model'] == 'FedCola_IMG_TXT':
                        outputs = model([inputs, targets], feat_out=True)
                    elif config['model'] == 'FedCola_IMG':
                        outputs = model([inputs,None])[0]
                    elif config['model'] == 'FedCola_TXT':
                        outputs = model([None, inputs])[1]
                else:
                    outputs = model(inputs)
                if config['model'] == 'FedCola_IMG_TXT':
                    loss = loss_fn(*outputs, torch.tensor([1.0]).to(**setup))
                else:
                    loss, _, _ = loss_fn(outputs, targets)
                loss.backward()
                optimizer.step()
                logger.info(f"loss: {loss.item()} at epoch {epoch} batch {i}")
        
            logger.info(f"Epoch {epoch} training loss: {loss.item()}")

            # save the model checkpoint at each epoch
            if config['save_model']:
                save_path = os.path.join(save_dir, f"model_epoch_{epoch}.pt")
                torch.save(model.state_dict(), save_path)
                logger.info(f"Model {epoch} epoch checkpoint saved at {save_path}")

    # Print final timestamp
    logger.info(datetime.datetime.now().strftime("%A, %d %B %Y %I:%M%p"))
    logger.info('---------------------------------------------------')
    logger.info(f'Finished computations with time: {str(datetime.timedelta(seconds=time.time() - start_time))}')
    logger.info("output_dir: {}".format(save_dir))
    logger.info('-------------Job finished.-------------------------')


def main(variant='joint', argv=None, hydra=None):
    """Entry used by the shims and scripts/run_attack.py: parse the CLI, then run."""
    run(parse_args(argv), variant=variant, hydra=hydra)

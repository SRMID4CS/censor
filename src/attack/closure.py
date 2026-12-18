"""Dummy-input initialisation, the gradient-matching closure (all paper loss terms) and trial scoring.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).

Phase 2 (B01): `_gradient_closure` reads `CLIP_grad_mode` (src/attack/constants.py): the CLIP terms carry a gradient
to the closure's own modality (default `full`); `legacy` is numerically the pre-fix closure (golden set).
Phase 2 (B37): the text-side closure's CLIP weight is `CLIP_lambda_txt` (`clip_side_weight`; 'same' = legacy).
Phase 2 (B11): gradient matching, C_m and Q_m use only parameters the dummy input can reach (`reachable_target`;
`match_reachable_only: false` = legacy). Phase 2 (B10): an unknown confidence schedule / decay raises.
Phase 2 (B12): the `image_norm` / `group_lazy` divisor is the H*W of the image actually optimised (`image_area`;
`image_norm_from_input: false` = legacy `imsize_dict[dataset]**2`).
Phase 2 (B38): unless `early_stop: none`, each call also stores `self._es_obs` = (gradient-matching loss, C_img,
C_txt) for the stop rule of the joint loops (src/attack/early_stop.py); read only, the loss is unchanged.
Phase 2 (B46): the CLIP terms take the closure's side from the caller (`side='img'|'txt'`), not from the subset
string: with `indices='def'` or a list subset the old test `'img' in indices` picked the text side for the image
closure. `side=None` (legacy callers) keeps the old rule, which every golden / paper subset string satisfies.
Phase 2 (B53): the patch prior has the GradViT form by default (`patch_prior_form`, src/attack/priors.py).
prep Phase C: `clip_schedule` picks lambda(t) of the CWSF term (F2, src/attack/schedules.py; `legacy` = the code
above it, unchanged); `img_match_weight` scales the image-side matching term (F3, 0 = prior-only); a Tracer on the
reconstructor (`self._tracer`) gets one line per due step (F1, src/attack/trace.py). The step context (t, T, layer,
restart) comes from the joint loops in `self._step_ctx[side]`.
`fast_closure` (owner 2026-12-11; default False = the body below unchanged): `_fast_plan` / `_fast_match` replace the
full-gradient + per-parameter-loop block with src/attack/fast_match.py (same terms, lean; 1.5-1.7x per job).
"""
import logging

import torch

import defense
from inversefed.indices_fedcola import select_indices_fedcola
from inversefed.metrics import total_variation as TV
from utils.data_holder import DataHolder
from utils.text_utils import de_embed_text, get_text_from_tokens

from src.attack import fast_match as fm
from src.attack.clip_cache import ClipCache
from src.attack.constants import (CLIP_CONF_DECAYS, CLIP_CONF_SCHEDULES, CLIP_GRAD_MODES, CLIP_SCHEDULES, CLIP_TXT_GATES,
                                  imsize_dict)
from src.attack.cross_modal import clip_image_embedding, clip_text_embedding, clip_text_embedding_st
from src.attack.costs import reconstruction_costs
from src.attack.priors import patch_prior, patch_prior_loss  # noqa: F401 (patch_prior_loss: the frozen closure's global, T7d)
from src.attack.schedules import NEEDS_CONF, cosine_t, warmup_conf

logger = logging.getLogger("inversefed.reconstruction_algorithms")  # the same logger object as before the move


def closure_side(indices, side=None):
    """The closure's own modality for the CLIP terms (Phase 2, ledger B46): the caller's `side` ('img' | 'txt'); when
    a legacy caller passes none, the pre-B46 rule `'img' in indices` (right for every `fedcola_*` subset string,
    wrong for 'def' and for list subsets)."""
    if side is None:
        return 'img' if 'img' in indices else 'txt'
    if side not in ('img', 'txt'):
        raise ValueError(f"closure side={side!r} must be 'img' or 'txt' (ledger B46)")
    return side


def clip_side_weight(config, indices, weight, side=None):
    """lambda of a CLIP term in this closure (Phase 2, ledger B37). An image-side closure (closure_side, B46) uses the
    term's own weight (CLIP_loss / CLIP_fused_loss / CLIP_confidence_loss = lambda^(0)); a text-side closure uses
    CLIP_lambda_txt, unless that is 'same' (legacy: both sides share the term weight)."""
    txt = config.get('CLIP_lambda_txt', 'same')
    return weight if (closure_side(indices, side) == 'img' or txt == 'same') else txt


def _spec_label(indices):
    """A short log label of a subset spec (a resolved grp: subset is a long index list)."""
    return indices if isinstance(indices, str) else f"<list of {len(indices)}>"


def reachable_target(target, unreachable):
    """The target gradient with every parameter the dummy input cannot reach set to zero (Phase 2, ledger B11).

    The victim's true gradient comes from token ids, so it includes the BERT word-embedding table (30522 x 384). The
    dummy caption enters as `inputs_embeds`, never touches that table, and its gradient there is None (-> zeros). A
    zero target on those parameters removes them from every cosine (dot product and both norms), from Q_m's
    ||g' - g|| / ||g|| and from the l2 difference: the score then measures only what the attack can actually match,
    so C_txt / Q_txt / the text matching cosine can reach 1. `unreachable` = per-parameter `grad is None` flags."""
    return [torch.zeros_like(t) if u else t for t, u in zip(target, unreachable)]


def image_area(config, x):
    """Divisor of the `image_norm` / `group_lazy` priors (Phase 2, ledger B12): H * W of the image tensor `x` itself.

    Legacy (`image_norm_from_input: false`) looked the size up by dataset name, `imsize_dict[dataset] ** 2`; that is
    32**2 for `CIFAR100`, whose unimodal client feeds 224 x 224 images (golden G7 main.log: input (3, 224, 224)), so
    the term was 49x stronger there than on `CIFAR100_MM`, and a dataset missing from the table raised KeyError."""
    if config.get('image_norm_from_input', True):
        return x.shape[-2] * x.shape[-1]
    return imsize_dict[config['dataset']] ** 2


class ClosureMixin:
    """Dummy image / caption init, `_gradient_closure` and `_score_trial`; mixed into GradientReconstructor."""

    def _image_area(self, x):
        """B12: `image_area` for this run; logs once which divisor is used (and the legacy one if it differs)."""
        area = image_area(self.config, x)
        if not getattr(self, '_b12_logged', False):
            self._b12_logged = True
            legacy = imsize_dict.get(self.config.get('dataset'))
            legacy = 'n/a (dataset not in imsize_dict)' if legacy is None else legacy ** 2
            logger.info(f"[B12] image_norm / group_lazy divisor = {area} (input {tuple(x.shape[-2:])}, "
                        f"image_norm_from_input={self.config.get('image_norm_from_input', True)}); "
                        f"legacy dataset-key divisor = {legacy}")
        return area

    def _match_target(self, target, raw_gradient):
        """B11: the target gradient the closure / scorer compare with (`reachable_target`, cached per target).
        `raw_gradient` is the dummy gradient BEFORE None -> zeros. `match_reachable_only: false` = legacy (unchanged)."""
        if not self.config.get('match_reachable_only', True):
            return target
        unreachable = tuple(g is None for g in raw_gradient)
        if not any(unreachable):
            return target
        cache = getattr(self, '_b11_cache', None)
        if cache is None or cache[0] is not target or cache[1] != unreachable:   # holds `target`, so `is` is safe
            self._b11_cache = (target, unreachable, reachable_target(target, unreachable))
            self._log_unreachable(target, unreachable)
        return self._b11_cache[2]

    def _log_unreachable(self, target, unreachable):
        """One INFO line per target: which parameters are excluded and the C_txt ceiling they imposed before B11."""
        names = [n for (n, _), u in zip(self.model.named_parameters(), unreachable) if u]
        sq = [t.detach().float().pow(2).sum().item() for t in target]
        dropped = sum(s for s, u in zip(sq, unreachable) if u)
        txt = select_indices_fedcola(self.model, select=["txt_embedding", "txt_blocks"])
        txt_all = sum(sq[k] for k in txt)
        txt_drop = sum(sq[k] for k in txt if unreachable[k])
        ceiling = ((txt_all - txt_drop) / txt_all) ** 0.5 if txt_all > 0 else float('nan')
        logger.info(f"[B11] excluded {len(names)} unreachable parameter(s) from matching / C_m / Q_m: {names}; "
                    f"their share of ||target grad||^2: total {dropped / max(sum(sq), 1e-30):.4f}, text set "
                    f"{txt_drop / max(txt_all, 1e-30):.4f} -> pre-fix C_txt ceiling {ceiling:.4f}")

    def _fast_plan(self, indices, es_watch):
        """fast_closure (src/attack/fast_match.py): the cached Plan for this subset spec, or None = the legacy closure
        body (key off, or a setting the fast path does not cover; logged once per spec)."""
        if not self.config.get('fast_closure', False):
            return None
        cfg = self.config
        mm = cfg['model'] == 'FedCola_IMG_TXT'
        sets = bool(es_watch or (mm and (cfg['CLIP_fused_loss'] > 0 or cfg['CLIP_confidence_loss'] > 0)))
        key = (indices if isinstance(indices, str) else tuple(indices), sets)
        plans = self.__dict__.setdefault('_fast_plans', {})
        if key not in plans:
            why = fm.fast_supported(cfg, indices, self.model, len(list(self.model.parameters())))
            if why:
                logger.info(f"[fast_closure] legacy closure body for indices={_spec_label(indices)}: {why}")
                plans[key] = None
            else:
                plans[key] = fm.make_plan(self.model, indices, sets)
                p = plans[key]
                logger.info(f"[fast_closure] indices={_spec_label(indices)}: gradients for {len(p.need)} of "
                            f"{len(p.params)} parameters, matched subset {len(p.sub)}")
        return plans[key]

    def _fast_match(self, plan, loss, target_raw, es_watch):
        """fast_closure: (matching loss, (C_img, C_txt) floats for the stop rule or None); sets quality_* /
        confidence_* exactly where the legacy body does. Same math as reconstruction_costs / compute_quality /
        compute_confidence on the zero-filled full gradient (tests/attack/test_fast_closure.py)."""
        cfg = self.config
        g = torch.autograd.grad(loss, [plan.params[k] for k in plan.need], create_graph=True, allow_unused=True)
        grads = dict(zip(plan.need, g))
        # B11 on the parameters this closure reads (the others are never read; marked reachable = target unchanged)
        target = self._match_target(target_raw, [grads[k] if k in grads else True for k in range(len(plan.params))])
        cache = self.__dict__.setdefault('_fast_tcache', fm.TargetCache())
        rec_loss = fm.sim_cost(grads, target, plan.sub, cache)
        mm = cfg['model'] == 'FedCola_IMG_TXT'
        if cfg['CLIP_fused_loss'] > 0 and mm:
            self.quality_img = fm.quality(grads, target, plan.img_all, cache)
            self.quality_txt = fm.quality(grads, target, plan.txt_all, cache)
        conf_on = cfg['CLIP_confidence_loss'] > 0 and mm
        if conf_on:
            self.confidence_img = fm.confidence(grads, target, plan.img_all, cache)
            self.confidence_txt = fm.confidence(grads, target, plan.txt_all, cache)
        es_conf = None
        if es_watch:   # B38: the same C_m values the legacy body recomputes under no_grad
            with torch.no_grad():
                if conf_on:
                    c_img, c_txt = self.confidence_img, self.confidence_txt
                else:
                    c_img = fm.confidence(grads, target, plan.img_all, cache)
                    c_txt = fm.confidence(grads, target, plan.txt_all, cache)
                es_conf = (c_img.item(), c_txt.item())
        return rec_loss, es_conf

    def _clip_txt_gated(self, ctx):
        """`clip_txt_gate` (owner 2026-12-18, after X02 / B37): True = skip the text-side CWSF term in this step.
        `conf`: off for good (latched per restart) from the first text step whose C_txt (this step's, set by the
        matching block above) reaches `early_stop_conf_txt`. X02 measured the caption reach the exact text and then
        drift: the CLIP term (lambda >= e^-alpha * lambda_0 under exp_conf) outweighs the text matching loss late."""
        gate = self.config.get('clip_txt_gate', 'none')
        if gate == 'none':
            return False
        if gate != 'conf':
            raise ValueError(f"clip_txt_gate={gate!r} is not one of {CLIP_TXT_GATES}")
        latch = self.__dict__.setdefault('_clip_txt_off', {})
        key = ctx[3] if ctx is not None else 0
        if not latch.get(key):
            c_txt = getattr(self, 'confidence_txt', None)
            if c_txt is not None and float(c_txt) >= self.config['early_stop_conf_txt']:
                latch[key] = True
                logger.info(f"[clip_txt_gate] restart {key}: text-side CLIP term off at text step "
                            f"{ctx[0] if ctx is not None else '?'} (C_txt={float(c_txt):.4f})")
        return bool(latch.get(key))

    def _init_text_embeds(self, shape):
        """
        Initialize dummy text embeddings for reconstruction attack.
        Mirrors _init_images logic but for text data.

        Returns:
            List[Tensor]: List of shape (restarts, num_images, seq_len, embed_dim)
        """
        logger.info(f"Initializing text embeddings with shape: {shape}")
        shape = (self.config['restarts'], self.num_images, shape[-2], shape[-1])  # shape is (seq_len, embed_dim)
        init_txt = self.config.get('init_text', self.config['init'])

        data_holder = DataHolder()

        # if self.text_embeds is not None:
        #     # Reuse old data if present, resized if needed
        #     return [text.detach().clone().to(self.device) for text in self.text_embeds]
        if init_txt == 'randn':
            return torch.randn(shape, **self.setup)
        elif init_txt == 'rand':
            return (torch.rand(shape, **self.setup) - 0.5) * 2
        elif init_txt == 'zeros':
            return torch.zeros(shape, **self.setup)
        elif init_txt == 'smart':
            embed = torch.randn(shape, **self.setup)
            # first token is always [CLS]
            cls_token_embedding = data_holder.get('cls_token_embedding').detach().clone()
            cls_token_embedding = cls_token_embedding.unsqueeze(0).unsqueeze(0).detach().clone().repeat(shape[0], shape[1], 1)
            embed[:, :, 0, :] = cls_token_embedding
            # last 1/2 of tokens are [PAD]
            pad_token_embedding = data_holder.get('pad_token_embedding').detach().clone()
            pad_token_embedding = pad_token_embedding.unsqueeze(0).unsqueeze(0).detach().clone().repeat(shape[0], shape[1], 1)
            half = shape[2] // 2
            embed[:, :, half:, :] = pad_token_embedding.unsqueeze(2).repeat(1, 1, shape[2] - half, 1)
            embed = embed.detach().clone().to(self.device)
            return embed
        elif init_txt == 'ground_truth':
            # provide ground truth text for mm reconstruction 
            # to see impact of perfect text reconstruction
            gt = data_holder.get('ground_truth_text')
            # correct gt list of len (num_images) [(seq_len, embed_dim)] to (restarts, num_images, seq_len, embed_dim)
            gt_corrected = [torch.stack([gt[i].detach().clone().to(self.device) for i in range(len(gt))]) for j in range(self.config['restarts'])]
            return gt_corrected
        else:
            raise ValueError(f"Unknown init type: {self.config['init']}")

    def _init_images(self, img_shape):
        # if self.images is not None:
        #     return [img.detach().clone().to(self.device) for img in self.images]
        if self.config['init'] == 'randn':
            return torch.randn((self.config['restarts'], self.num_images, *img_shape), **self.setup)
        elif self.config['init'] == 'rand':
            return (torch.rand((self.config['restarts'], self.num_images, *img_shape), **self.setup) - 0.5) * 2
        elif self.config['init'] == 'zeros':
            return torch.zeros((self.config['restarts'], self.num_images, *img_shape), **self.setup)
        else:
            raise ValueError()

    def _gradient_closure(self, optimizer, x_trial, input_gradient, label, losses, indices='def', modality='img',
                          side=None):

        data_holder = DataHolder()
        img_side = closure_side(indices, side) == 'img'   # B46: the CLIP terms' side (see closure_side)
        clip_grad_mode = self.config['CLIP_grad_mode']
        if clip_grad_mode not in CLIP_GRAD_MODES:
            raise ValueError(f"CLIP_grad_mode={clip_grad_mode!r} is not one of {CLIP_GRAD_MODES} (ledger B01)")

        def clip_pair(x_trial_clamp, recon_sentence, text_embeds):
            """(z_img, z_txt) for the CLIP terms (B01). `legacy`: the pre-fix constants (no gradient). Otherwise the
            closure's OWN modality carries the gradient and the other one is a target: an image-subset closure
            (img_side, B46 — the side test the terms below also use) differentiates the image; a text-subset
            closure differentiates the dummy caption (`full` only; straight-through surrogate, cross_modal.py)."""
            if clip_grad_mode == 'legacy':
                return self.compute_clip_embeddings(x_trial_clamp.detach(), recon_sentence)
            if not isinstance(recon_sentence, str):   # B22 / F10: a batch > 1, one caption per pair
                return clip_pair_batch(x_trial_clamp, recon_sentence, text_embeds)
            text = self.extract_text_between_tags(recon_sentence)
            cache = self.__dict__.setdefault('_clip_cache', ClipCache()) if self.config.get('clip_cache', False) else None

            def text_exact():   # clip_cache: the caption's no-grad CLIP embedding, reused per string
                if cache is None:
                    return clip_text_embedding(self.CLIP_model, self.CLIP_processor, text, self.device)
                return cache.text((id(self.CLIP_model), text),
                                  lambda: clip_text_embedding(self.CLIP_model, self.CLIP_processor, text, self.device))
            if img_side:
                z_img = clip_image_embedding(self.CLIP_model, self.CLIP_processor, x_trial_clamp, self.device)
                if cache is not None:
                    cache.image_put(x_trial_clamp, z_img)
                return z_img, text_exact()
            with torch.no_grad():
                z_img = cache.image_get(x_trial_clamp) if cache is not None else None
                if z_img is None:
                    z_img = clip_image_embedding(self.CLIP_model, self.CLIP_processor, x_trial_clamp, self.device)
            if clip_grad_mode == 'full' and self.config['init_text'] != 'ground_truth':
                z_txt = clip_text_embedding_st(self.CLIP_model, self.CLIP_processor, text, text_embeds,
                                               data_holder.get('bert_embedding').word_embeddings.weight,
                                               data_holder.get('bert_tokenizer'), self.config['CLIP_text_tau'], self.device,
                                               z_exact=text_exact() if cache is not None else None)
            else:
                z_txt = text_exact()
            return z_img, z_txt

        def clip_pair_batch(x_trial_clamp, sentences, text_embeds):
            """B22 / F10 (batch > 1): row j of (z_img, z_txt) = (dummy image j, decoded caption j) — the pairing of the
            victim's per-pair loss. Same rules as clip_pair, row by row; the image branch runs batched. (Legacy CLIP
            mode is refused for a batch by the batch gate, src/attack/gates.py.)"""
            texts = [self.extract_text_between_tags(s) for s in sentences]
            cache = self.__dict__.setdefault('_clip_cache', ClipCache()) if self.config.get('clip_cache', False) else None

            def text_exact(text):
                if cache is None:
                    return clip_text_embedding(self.CLIP_model, self.CLIP_processor, text, self.device)
                return cache.text((id(self.CLIP_model), text),
                                  lambda: clip_text_embedding(self.CLIP_model, self.CLIP_processor, text, self.device))
            z_exact = torch.cat([text_exact(t) for t in texts])
            if img_side:
                z_img = clip_image_embedding(self.CLIP_model, self.CLIP_processor, x_trial_clamp, self.device)
                if cache is not None:
                    cache.image_put(x_trial_clamp, z_img)
                return z_img, z_exact
            with torch.no_grad():
                z_img = cache.image_get(x_trial_clamp) if cache is not None else None
                if z_img is None:
                    z_img = clip_image_embedding(self.CLIP_model, self.CLIP_processor, x_trial_clamp, self.device)
            if clip_grad_mode == 'full' and self.config['init_text'] != 'ground_truth':
                z_txt = torch.cat([clip_text_embedding_st(self.CLIP_model, self.CLIP_processor, t, text_embeds[j],
                                                          data_holder.get('bert_embedding').word_embeddings.weight,
                                                          data_holder.get('bert_tokenizer'), self.config['CLIP_text_tau'],
                                                          self.device, z_exact=z_exact[j:j + 1])
                                   for j, t in enumerate(texts)])
            else:
                z_txt = z_exact
            return z_img, z_txt

        def decoded(batch_label, i):
            """(caption(s), text embeds) the CLIP terms read. One pair: batch_label[i] decoded (the legacy expression).
            A batch > 1 (B22 / F10): every row, as a list — pair j = dummy image j + dummy caption j."""
            rows = [batch_label[i]] if batch_label.shape[0] == 1 else list(batch_label)
            out = []
            for row in rows:
                if self.config['init_text'] != 'ground_truth':
                    sentence, _tokens = de_embed_text(row, bert_embedding=data_holder.get('bert_embedding'),
                                                      tokenizer=data_holder.get('bert_tokenizer'))
                else:
                    sentence = get_text_from_tokens(row, tokenizer=data_holder.get('bert_tokenizer'))
                out.append(sentence)
            if batch_label.shape[0] == 1:
                return out[0], batch_label[i]
            return out, batch_label

        def closure():
            # F1 / F2 (prep Phase C): this side's step context (t, T, layer, restart), set by the joint loops
            ctx = getattr(self, '_step_ctx', {}).get('img' if img_side else 'txt')
            tracer = getattr(self, '_tracer', None)
            tr = {} if (tracer is not None and tracer.due(ctx)) else None
            sim_cross = None
            # logger.info(f"label:{label}")
            num_images = label.shape[0]
            num_gradients = len(input_gradient)
            # logger.info("num_images:{} num_gradients:{}".format(num_images, num_gradients))
            batch_size = num_images // num_gradients
            # logger.info("batch_size:{}".format(batch_size))
            num_batch = num_images // batch_size

            total_loss = 0
            es_watch = self.config.get('early_stop', 'none') != 'none'   # B38: observed by the joint loops
            es_match, es_conf = 0.0, (None, None)
            if self.config['optim'] != "CMA-ES":
                optimizer.zero_grad()
            self.model.zero_grad()
            fast = self._fast_plan(indices, es_watch)   # fast_closure (src/attack/fast_match.py); None = legacy body
            for i in range(num_batch):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size
                batch_input = x_trial[start_idx:end_idx]
                batch_label = label[start_idx:end_idx]
                if self.config['model'] == "FedCola_IMG":
                    loss = self.loss_fn(self.model([batch_input, None])[0], batch_label)
                elif self.config['model'] == "FedCola_TXT":
                    loss = self.loss_fn(self.model([None, batch_input])[1], batch_label)
                elif self.config['model'] == "FedCola_IMG_TXT":
                    loss = self.loss_fn(*self.model([batch_input, batch_label], feat_out=True), torch.tensor([1.0]).to(self.device))
                else:
                    loss = self.loss_fn(self.model(batch_input), batch_label)
                if fast is not None:   # fast_closure: same terms, lean (src/attack/fast_match.py)
                    rec_loss, fast_conf = self._fast_match(fast, loss, input_gradient[i], es_watch)
                    if es_watch:
                        es_conf = fast_conf
                else:
                    # Fix to allow unused since the attack bypasses the BERT model,
                    # only the positional and type encodings are used and doesn't participate in the loss
                    gradient = torch.autograd.grad(loss, self.model.parameters(), create_graph=True, allow_unused=True)
                    # Uncomment the following line to debug unused parameters
                    # for g, p in zip(gradient, self.model.parameters()):
                    #     if g is None:
                    #         print(f"Parameter {p.shape} is unused in this forward pass.")
                    # Output would be like: "Parameter torch.Size([30522, 384]) is unused in this forward pass."
                    target = self._match_target(input_gradient[i], gradient)   # B11: before None -> zeros
                    gradient = [g if g is not None else torch.zeros_like(p) for g, p in zip(gradient, self.model.parameters())]

                    # Compute quality and confidence for each modality
                    img_indices = select_indices_fedcola(self.model, select=["img_embedding", "img_blocks"])
                    txt_indices = select_indices_fedcola(self.model, select=["txt_embedding", "txt_blocks"])

                    # Compute L2-based quality for CLIP_fused_loss
                    if self.config['CLIP_fused_loss'] > 0 and self.config['model'] == 'FedCola_IMG_TXT':
                        self.quality_img = self.compute_quality(gradient, target, img_indices)
                        self.quality_txt = self.compute_quality(gradient, target, txt_indices)

                    # Compute cosine similarity-based confidence for CLIP_confidence_loss
                    if self.config['CLIP_confidence_loss'] > 0 and self.config['model'] == 'FedCola_IMG_TXT':
                        self.confidence_img = self.compute_confidence(gradient, target, img_indices)
                        self.confidence_txt = self.compute_confidence(gradient, target, txt_indices)
                    if es_watch:   # B38: C_img / C_txt for the stop rule (read only: no graph, no RNG)
                        with torch.no_grad():
                            es_conf = (self.compute_confidence(gradient, target, img_indices).item(),
                                       self.compute_confidence(gradient, target, txt_indices).item())

                    #apply defense
                    if self.config['defense_method'] is not None:
                        if 'noise' in self.config['defense_method']:
                            # gradient = defense.additive_noise(gradient, std=self.config['defense_setting']['noise'])
                            pass
                        if 'clipping' in self.config['defense_method']:
                            gradient = defense.gradient_clipping(gradient, bound=self.config['defense_setting']['clipping'])
                        if 'compression' in self.config['defense_method']:
                            gradient = defense.gradient_compression(gradient, percentage=self.config['defense_setting']['compression'])
                        if 'representation' in self.config['defense_method']: # for ResNet
                            mask = input_gradient[0][-2][0]!=0
                            gradient[-2] = gradient[-2] * mask
                    torch.cuda.empty_cache()
                    rec_loss = reconstruction_costs([gradient], target,
                                                    cost_fn=self.config['cost_fn'], indices=indices,
                                                    weights=self.config['weights'], model = self.model)
                if es_watch:   # B38: the gradient-matching loss alone (the plateau rule ignores the priors)
                    es_match += rec_loss.item()
                match_w = self.config.get('img_match_weight', 1.0) if img_side else 1.0
                if tr is not None:
                    raw = rec_loss.item()
                    tr['match'] = tr.get('match', 0.0) + raw
                    tr['match_w'] = tr.get('match_w', 0.0) + match_w * raw
                if match_w != 1.0:   # F3 (prep Phase C): image-side matching weight; prior-only = 0
                    rec_loss = rec_loss * match_w

                if self.config['total_variation'] > 0 and (self.config['model'] == 'FedCola_IMG' or self.config['model'] == 'FedCola_IMG_TXT') and ('img' in modality):
                    tv_loss = TV(x_trial)
                    rec_loss += self.config['total_variation'] * tv_loss
                    losses[0] = tv_loss.item()
                if self.config['bn_stat'] > 0:
                    bn_loss = 0
                    first_bn_multiplier = 10.
                    rescale = [first_bn_multiplier] + [1. for _ in range(len(self.bn_layers)-1)]
                    for i, (my, pr) in enumerate(zip(self.bn_layers, self.bn_prior)):
                        bn_loss += rescale[i] * (torch.norm(pr[0] - my.mean_var[0], 2) + torch.norm(pr[1] - my.mean_var[1], 2))
                    rec_loss += self.config['bn_stat'] * bn_loss
                    losses[1] = bn_loss.item()
                if self.config['image_norm'] > 0:
                    norm_loss = torch.norm(x_trial, 2) / self._image_area(x_trial)   # B12
                    rec_loss += self.config['image_norm'] * norm_loss
                    losses[2] = norm_loss.item()
                if self.do_group_mean and self.config['group_lazy'] > 0:
                    group_loss =  torch.norm(x_trial - self.group_mean, 2) / self._image_area(x_trial)   # B12
                    rec_loss += self.config['group_lazy'] * group_loss
                    losses[3] = group_loss.item()
                if self.config['z_norm'] > 0:
                    if self.dummy_z != None:
                        z_loss = torch.norm(self.dummy_z, 2)
                        rec_loss += self.config['z_norm'] * z_loss
                if self.config['KLD'] > 0:   
                    if self.generative_model_name == 'BigGAN': 
                        KLD = -0.5 * torch.sum(1 + torch.log(torch.std(self.dummy_z.squeeze(), unbiased=False, axis=-1).pow(2) + 1e-10) - torch.mean(self.dummy_z.squeeze(), axis=-1).pow(2) - torch.std(self.dummy_z.squeeze(), unbiased=False, axis=-1).pow(2))
                        rec_loss += self.config['KLD'] * KLD
                        losses[4] = KLD.item()

                if self.config['patch_prior'] > 0 and (self.config['model'] == 'FedCola_IMG' or self.config['model'] == 'FedCola_IMG_TXT') and ('img' in modality):
                    patch_prior_loss_value = patch_prior(x_trial, self.config['patch_size'],
                                                         self.config.get('patch_prior_form', 'gradvit'))   # B53
                    rec_loss += patch_prior_loss_value * self.config['patch_prior']
                    losses[5] = patch_prior_loss_value.item()
                
                if self.config['CLIP_loss'] > 0 and self.config['model'] == 'FedCola_IMG_TXT':
                    dm, ds = self.mean_std
                    x_trial_clamp = torch.clamp(x_trial * ds + dm, 0, 1)
                    recon_sentence, text_embeds = decoded(batch_label, i)   # B22 / F10: a list for a batch > 1
                    if clip_grad_mode == 'legacy':
                        clip_loss = 1 - self.clip_similarity(x_trial_clamp.detach(), recon_sentence, device=self.device)
                    else:
                        z_img, z_txt = clip_pair(x_trial_clamp, recon_sentence, text_embeds)
                        clip_loss = 1 - torch.nn.functional.cosine_similarity(z_img, z_txt, dim=-1).mean()
                    rec_loss += clip_side_weight(self.config, indices, self.config['CLIP_loss'], side) * clip_loss
                    losses[6] = clip_loss.item()
                    if tr is not None:   # F1
                        lam = clip_side_weight(self.config, indices, self.config['CLIP_loss'], side)
                        tr.update(clip=losses[6], lam=lam, clip_w=lam * losses[6])

                # Add fused CLIP loss
                if self.config['CLIP_fused_loss'] > 0 and self.config['model'] == 'FedCola_IMG_TXT':
                    dm, ds = self.mean_std
                    x_trial_clamp = torch.clamp(x_trial * ds + dm, 0, 1)
                    
                    recon_sentence, text_embeds = decoded(batch_label, i)   # B22 / F10: a list for a batch > 1

                    # Get CLIP embeddings (Eq. 4)
                    z_img, z_txt = clip_pair(x_trial_clamp, recon_sentence, text_embeds)

                    # Compute normalized quality weights (Eq. 3)
                    quality_sum = self.quality_img + self.quality_txt
                    if quality_sum > 1e-10:
                        w_img = self.quality_img / quality_sum
                        w_txt = self.quality_txt / quality_sum
                    else:
                        w_img = w_txt = torch.tensor(0.5, device=self.device)
                    if clip_grad_mode != 'legacy':   # B01: Eq. (3) weights are scalars; the gradient flows via CLIP only
                        w_img, w_txt = w_img.detach(), w_txt.detach()

                    # Compute fused embedding (Eq. 5)
                    z_fused = self.compute_fused_embedding(z_img, z_txt, w_img, w_txt)
                    
                    # Compute fused cross-modal regularization (Eq. 6)
                    # Using cosine distance
                    clip_fused_loss_img = 1 - torch.nn.functional.cosine_similarity(
                        z_img, z_fused, dim=-1).mean()
                    clip_fused_loss_txt = 1 - torch.nn.functional.cosine_similarity(
                        z_txt, z_fused, dim=-1).mean()

                    clip_fused_loss = clip_fused_loss_img if img_side else clip_fused_loss_txt

                    rec_loss += clip_side_weight(self.config, indices, self.config['CLIP_fused_loss'], side) * clip_fused_loss
                    if tr is not None:   # F1
                        lam = clip_side_weight(self.config, indices, self.config['CLIP_fused_loss'], side)
                        tr.update(clip=clip_fused_loss.item(), lam=lam, clip_w=lam * clip_fused_loss.item(),
                                  w_img=float(w_img), w_txt=float(w_txt), Q_img=float(self.quality_img),
                                  Q_txt=float(self.quality_txt))

                    # Check convergence (Eq. 7)
                    sim_cross = torch.nn.functional.cosine_similarity(z_img, z_txt, dim=-1).mean()
                    if sim_cross > self.config['CLIP_convergence_threshold']:
                        logger.info(f"Cross-modal convergence achieved: sim={sim_cross:.4f}")
                    
                    # Store for logging
                    losses[6] = clip_fused_loss.item()

                # Add confidence-aware cross-modal regularization (Intrinsic-Extrinsic synergy)
                clip_sched = self.config.get('clip_schedule', 'legacy')   # F2 (src/attack/schedules.py)
                if clip_sched not in CLIP_SCHEDULES:
                    raise ValueError(f"clip_schedule={clip_sched!r} is not one of {CLIP_SCHEDULES} (prep Phase C F2)")
                txt_gated = (not img_side) and self._clip_txt_gated(ctx)   # owner 2026-12-18: text term off after C_txt >= theta
                if txt_gated and tr is not None:
                    tr.update(lam=0.0, clip_w=0.0)
                if self.config['CLIP_confidence_loss'] > 0 and self.config['model'] == 'FedCola_IMG_TXT' and clip_sched != 'none' \
                        and not txt_gated:
                    dm, ds = self.mean_std
                    x_trial_clamp = torch.clamp(x_trial * ds + dm, 0, 1)
                    
                    recon_sentence, text_embeds = decoded(batch_label, i)   # B22 / F10: a list for a batch > 1

                    # Get CLIP embeddings (Eq. 4)
                    z_img, z_txt = clip_pair(x_trial_clamp, recon_sentence, text_embeds)

                    # Compute global confidence (average of modality confidences)
                    global_confidence = (self.confidence_img + self.confidence_txt) / 2.0
                    
                    # Compute softmax-normalized weights using confidence with temperature
                    tau = self.config.get('CLIP_confidence_temp', 1.0)
                    exp_img = torch.exp(self.confidence_img / tau)
                    exp_txt = torch.exp(self.confidence_txt / tau)
                    exp_sum = exp_img + exp_txt
                    
                    if exp_sum > 1e-10:
                        w_img = exp_img / exp_sum
                        w_txt = exp_txt / exp_sum
                    else:
                        w_img = w_txt = torch.tensor(0.5, device=self.device)
                    if clip_grad_mode != 'legacy':   # B01: w_m (Eq. conf-weight) are scalars; gradient via CLIP only
                        w_img, w_txt = w_img.detach(), w_txt.detach()

                    # Compute fused embedding (Eq. 5) with confidence-based weights
                    z_fused = self.compute_fused_embedding(z_img, z_txt, w_img, w_txt)
                    
                    # Dynamic lambda scheduling based on confidence
                    schedule_mode = self.config.get('CLIP_confidence_schedule', False)
                    if schedule_mode not in CLIP_CONF_SCHEDULES:   # B10: used to fall back to global_avg silently
                        raise ValueError(f"CLIP_confidence_schedule={schedule_mode!r} is not one of "
                                         f"{CLIP_CONF_SCHEDULES} (ledger B10)")
                    conf = global_confidence   # B10: the C the schedule uses (logged below); static: average
                    if clip_sched in NEEDS_CONF and not schedule_mode:
                        raise ValueError(f"clip_schedule={clip_sched} needs a confidence mode in "
                                         "CLIP_confidence_schedule (global_min / global_avg / modality_specific)")
                    if schedule_mode:
                        alpha = self.config.get('CLIP_confidence_alpha', 2.0)
                        decay_type = self.config.get('CLIP_conf_shed_decay', 'exponential')
                        if decay_type not in CLIP_CONF_DECAYS:     # B10: used to fall back to exponential silently
                            raise ValueError(f"CLIP_conf_shed_decay={decay_type!r} is not one of {CLIP_CONF_DECAYS} "
                                             "(ledger B10)")

                        # Compute confidence value based on schedule mode
                        if schedule_mode == 'global_avg':
                            conf = (self.confidence_img + self.confidence_txt) / 2.0
                        elif schedule_mode == 'global_min':
                            conf = torch.min(self.confidence_img, self.confidence_txt)
                        elif schedule_mode == 'modality_specific':
                            conf = self.confidence_img if img_side else self.confidence_txt

                    lambda_0 = clip_side_weight(self.config, indices, self.lambda_cross_initial, side)   # B37: per side
                    if clip_sched in ('legacy', 'exp_conf') and schedule_mode:
                        # Compute lambda_cross based on decay type
                        if decay_type == 'bell':
                            bell_k = self.config.get('CLIP_confidence_bell_k', 4.0)
                            lambda_cross = lambda_0 * bell_k * conf * (1 - conf)
                        else:  # 'exponential' (default)
                            lambda_cross = lambda_0 * torch.exp(-alpha * conf)
                    elif clip_sched in ('legacy', 'constant'):
                        # Static weight if scheduling is disabled
                        lambda_cross = clip_side_weight(self.config, indices, self.config['CLIP_confidence_loss'], side)
                    elif clip_sched == 'cosine_t':   # F2: time only
                        if ctx is None:
                            raise ValueError("clip_schedule=cosine_t needs the step context (joint loops only)")
                        lambda_cross = cosine_t(lambda_0, ctx[0], ctx[1])
                    else:   # warmup_conf (F2): latched per restart and side
                        latch = self.__dict__.setdefault('_warmup_on', {})
                        key = (ctx[3] if ctx is not None else 0, 'img' if img_side else 'txt')
                        lambda_cross, latch[key] = warmup_conf(
                            lambda_0, conf, alpha, self.config.get('clip_warmup_theta', 0.9),
                            self.config.get('clip_warmup_rho', 0.1), latch.get(key, False))
                    if clip_grad_mode != 'legacy' and torch.is_tensor(lambda_cross):   # B01: lambda(t) is a scalar
                        lambda_cross = lambda_cross.detach()

                    # Compute confidence-aware cross-modal regularization (Eq. 6)
                    # Using cosine distance to penalize misalignment
                    clip_confidence_loss_img = 1 - torch.nn.functional.cosine_similarity(
                        z_img, z_fused, dim=-1).mean()
                    clip_confidence_loss_txt = 1 - torch.nn.functional.cosine_similarity(
                        z_txt, z_fused, dim=-1).mean()
                    
                    # Apply to current modality based on indices
                    clip_confidence_loss = clip_confidence_loss_img if img_side else clip_confidence_loss_txt
                    
                    rec_loss += lambda_cross * clip_confidence_loss
                    if tr is not None:   # F1
                        tr.update(clip=clip_confidence_loss.item(), lam=float(lambda_cross),
                                  clip_w=float(lambda_cross) * clip_confidence_loss.item(),
                                  w_img=float(w_img), w_txt=float(w_txt), conf=float(conf))

                    # Check convergence: when cross-modal similarity is high
                    sim_cross = torch.nn.functional.cosine_similarity(z_img, z_txt, dim=-1).mean()
                    if sim_cross > self.config['CLIP_convergence_threshold']:
                        logger.info(f"Confidence-based cross-modal convergence: sim={sim_cross:.4f}, "
                                  f"confidence={conf:.4f} (C_img={self.confidence_img:.4f}, "
                                  f"C_txt={self.confidence_txt:.4f}, schedule={schedule_mode})")   # B10
                    
                    losses[6] = clip_confidence_loss.item()

                total_loss += rec_loss

            if es_watch:
                self._es_obs = (es_match, *es_conf)
            if self.config['optim'] != "CMA-ES":
                total_loss.backward()
            if tr is not None:   # F1: one trace line (values already computed; evaluation under no_grad)
                self._trace_line(tracer, tr, ctx, img_side, losses, es_conf, total_loss, x_trial,
                                 sim_cross)
            return total_loss
        return closure

    def _trace_line(self, tracer, tr, ctx, img_side, losses, es_conf, total_loss, x_trial, sim_cross):
        """F1 (prep Phase C): write one trace line from values the closure already computed (src/attack/trace.py)."""
        cfg = self.config
        rec = {'side': 'img' if img_side else 'txt', 't': ctx[0], 'T': ctx[1], 'layer': ctx[2], 'restart': ctx[3]}
        for name, k, wkey in (('tv', 0, 'total_variation'), ('image_norm', 2, 'image_norm'), ('kld', 4, 'KLD'),
                              ('patch', 5, 'patch_prior')):
            if losses[k]:
                rec[name], rec[name + '_w'] = losses[k], losses[k] * cfg.get(wkey, 0)
        rec.update(tr)
        c_img, c_txt = getattr(self, 'confidence_img', None), getattr(self, 'confidence_txt', None)
        if cfg.get('CLIP_confidence_loss', -1) <= 0:   # C_m from the stop rule's read-only copy (B38), if any
            c_img, c_txt = es_conf
        if c_img is not None:
            rec['C_img'], rec['C_txt'] = float(c_img), float(c_txt)
        if sim_cross is not None:
            rec['sim_cross'] = float(sim_cross)
        rec['total'] = total_loss.item()
        if img_side and tracer.eval_due(ctx):
            rec.update(tracer.evaluate(x_trial))
        tracer.write(rec)

    def _score_trial(self, x_trial, input_gradient, label, indices='def'):
        # logger.info(f"score_trial label type:{type(label)}")
        num_images = label.shape[0]

        num_gradients = len(input_gradient)
        batch_size = num_images // num_gradients
        num_batch = num_images // batch_size

        total_loss = 0
        for i in range(num_batch):
            self.model.zero_grad()
            x_trial.grad = None

            start_idx = i * batch_size
            end_idx = start_idx + batch_size
            batch_input = x_trial[start_idx:end_idx]
            batch_label = label[start_idx:end_idx]
            if self.config['model'] == "FedCola_IMG":
                loss = self.loss_fn(self.model([batch_input, None])[0], batch_label)
            elif self.config['model'] == "FedCola_TXT":
                loss = self.loss_fn(self.model([None, batch_input])[1], batch_label)
            elif self.config['model'] == "FedCola_IMG_TXT":
                loss = self.loss_fn(*self.model([batch_input, batch_label], feat_out=True), torch.tensor([1.0]).to(self.device))
            else:
                loss = self.loss_fn(self.model(batch_input), batch_label)
            gradient = torch.autograd.grad(loss, self.model.parameters(), create_graph=False, allow_unused=True)
            # Fix to allow unused since the attack bypasses the BERT model,
            # only the positional and type encodings are used and doesn't participate in the loss
            target = self._match_target(input_gradient[i], gradient)   # B11: before None -> zeros
            gradient = [g if g is not None else torch.zeros_like(p) for g, p in zip(gradient, self.model.parameters())]
            gradient = [grad for grad in gradient]
            #apply defense
            if self.config['defense_method'] is not None:
                if 'noise' in self.config['defense_method']:
                    # gradient = defense.additive_noise(gradient, std=self.config['defense_setting']['noise'])
                    pass
                if 'clipping' in self.config['defense_method']:
                    gradient = defense.gradient_clipping(gradient, bound=self.config['defense_setting']['clipping'])
                if 'compression' in self.config['defense_method']:
                    gradient = defense.gradient_compression(gradient, percentage=self.config['defense_setting']['compression'])
                if 'representation' in self.config['defense_method']: # for ResNet
                    mask = input_gradient[0][-2][0]!=0
                    gradient[-2] = gradient[-2] * mask

            rec_loss = reconstruction_costs([gradient], target,
                                    cost_fn=self.config['cost_fn'], indices=indices,
                                    weights=self.config['weights'], model = self.model)
            total_loss += rec_loss
        return total_loss

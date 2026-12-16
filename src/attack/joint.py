"""The joint image + text reconstructor (CXGIA): per-modality optimisers, DCBA layer search, joint loop.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).

Phase 2 (B04/B05): `joint_shared_recon` (default True) — one reconstruction per modality, each owned by its own
optimiser; a closure reads the other modality's current reconstruction detached. False = the pre-fix structure
(GAN path: text matched against an optimised copy of the random init image; GAN-free: both optimisers own both).
Phase 2 (B38): `early_stop` (default 'stop') — the text optimiser of each restart stops at its matching-loss plateau
(GAN path: only once the image search has ended; the image runs its budget unless `early_stop_img_plateau`);
each side records the step where its confidence C_m first held >= theta (with a snapshot, returned as an extra
result entry); 'trace' only logs, 'none' = the pre-B38 loops. Rules and the GAN-layer handling: src/attack/early_stop.py.
prep Phase C (F1 / F2): before each closure call the loops set `self._step_ctx[side] = (t, T, layer, restart)`: GAN
image t = steps of earlier layers + step, T = sum(steps); text t / T = its own step count and budget; GAN-free t =
iteration, T = that side's max iterations. Read by clip_schedule (cosine_t, warmup_conf latch) and the trace.
BigGAN class (owner 2026-12-12; src/attack/class_init.py): `ys_screen` picks each restart's start class by screening
all classes on the matching cost; `ys_lr` gives the class logits their own Adam group; `ys_tau_end` anneals the class
softmax over layer 0. `self.class_init_report` (screening + the class frozen at the end of layer 0) is written next to
the early-stop report. DEFAULT_CONFIG = the legacy code path.
"""
import logging

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from tqdm import tqdm

from inversefed.indices_fedcola import print_indices_summary
from inversefed.utils import project_onto_l1_ball
from utils.data_holder import DataHolder
from utils.text_utils import (de_embed_text, get_true_length, infer_label_length_convergence,
                              infer_label_perfect_match)

from src.attack import class_init
from src.attack.constants import save_interval
from src.attack.early_stop import converged_entry, new_run
from src.attack.gifd import SphericalOptimizer
from src.attack.text_convergence import new_tracker

logger = logging.getLogger("inversefed.reconstruction_algorithms")  # the same logger object as before the move


def _subset_label(spec):
    """F6 (prep Phase C): print_indices_summary (legacy) expects a string; a resolved grp: subset is an index list."""
    return spec if isinstance(spec, str) else f"list of {len(spec)} parameter indices"


class JointMixin:
    """Methods of MultimodalJointGradientReconstructor (listed FIRST in its bases, so they override GradientReconstructor's exactly as when they were defined in the class body)."""

    def reconstruct(self, input_data, labels, img_shape=(3, 32, 32), txt_shape=(20,384), dryrun=False, tol=None):
        """Reconstruct image from gradient."""
        if torch.is_tensor(input_data[0]):  
            self.input_data = [input_data]
        else:   # mutiple gradients
            self.input_data = input_data

        self.image_size = img_shape[1]
        start_time = time.time()
        ans = []

        self.img_shape = img_shape
        self.txt_shape = txt_shape
        
        # Print gradient indices configuration for debugging
        print_indices_summary(
            self.model, 
            img_indices=_subset_label(self.config.get('img_indices', 'def')),   # F6: grp: subsets are index lists
            txt_indices=_subset_label(self.config.get('txt_indices', 'def'))
        )

        self.images = self._init_images(img_shape)
        self.text_embeds = self._init_text_embeds(txt_shape)

        # Initialize dummy_z for GAN-based reconstruction
        self.dummy_z_global = None
        self.dummy_z_io = None
        self.class_init_report = None   # BigGAN class (src/attack/class_init.py); set on the GAN path below

        if self.config['img_recon_method'] == 'GAN_based':  # GAN applying
            self.init_var(None)
            if self.num_images > 1 and self.generative_model_name == 'BigGAN':   # F10: one class row per image
                self.ys = [class_init.batch_rows(y, self.num_images) for y in self.ys]
            self.dummy_z_global = [None for _ in range(self.config['restarts'])]
            for trial in range(self.config['restarts']):
                self.dummy_z_global[trial] = self.init_dummy_z(self.G, self.generative_model_name, self.num_images)

            #GIFD
            if self.config['gifd']:
                self.config['cost_fn'] = self.gifd_loss 
                self.config['optim'] = 'adam'
                self.config['KLD'] = -1
                self.dummy_z_io = [z.detach().clone().to(self.device).requires_grad_(True) for z in self.dummy_z_global]
                # ans += self.inter_optimizer(self.dummy_z_io, infer_labels, -1)
                if self.generative_model_name == 'BigGAN' and self.config['init_ys'] == 'optim':
                    self.class_init_report = {'screen': None, 'restarts': [{} for _ in range(self.config['restarts'])]}
                    if self.config.get('ys_screen', False):   # option 1: after init_var, so z / RNG are unchanged
                        self.ys, self.class_init_report['screen'] = class_init.screen_init(
                            self, self.dummy_z_io, [self.text_embeds[r] for r in range(self.config['restarts'])],
                            self.config['img_indices'])


        if self.config['img_recon_method'] == 'GAN_free':  #GAN-free method

            if self.config['geiping']:
                self.config['cost_fn'] = 'sim_cmpr0'
                self.config['image_norm'] = -1
                self.config['group_lazy'] = -1
        
        self._es = new_run(self.config, self.config['restarts'])   # B38: None for early_stop='none'
        self.early_stop_report = None
        self._tc = new_tracker(self.config, self.config['restarts'], DataHolder())   # B40: None for text_convergence='legacy'

        if self.config['img_recon_method'] == 'GAN_free' and self.config['txt_recon_method'] == 'GAN_free':
            x_i_hat, x_t_hat = self.joint_reconstructor()
            _, best_score_i, x_i_hat_best, _, _ = self.choose_optimal(x_i_hat, x_t_hat, dryrun=dryrun, indices=self.config.get('img_indices'))
            _, best_score_t, _, _, x_t_hat_best = self.choose_optimal(x_i_hat, x_t_hat, dryrun=dryrun, indices=self.config.get('txt_indices'))
            if self._tc is not None:   # B40: the convergence record of the restart whose text is reported
                DataHolder().set('label_convergence_metrics', self._tc.reported(self.last_optimal_index))
            stats_gp = {}
            stats_gp['opt'] = best_score_i + best_score_t
            ans.append(['joint'] + [x_i_hat_best, stats_gp, x_t_hat_best])
            if self._es is not None:   # B38: the result at the convergence points, next to the final one
                entry = converged_entry(self, self._es, 'joint_es_converged', x_i_hat, x_t_hat,
                                        self.config.get('img_indices'), self.config.get('txt_indices'))
                if entry is not None:
                    ans.insert(0, entry)   # first: the run loop takes the text metrics from the LAST entry

        elif self.config['img_recon_method'] == 'GAN_based' and self.config['txt_recon_method'] == 'GAN_free':
            ans = self.joint_inter_optimizer()

        if self._es is not None:   # B38: per restart and side: steps run, convergence step, plateaus, stop reason
            self._es.log_summary()
            self.early_stop_report = self._es.report()
        logger.info(f'Total time: {time.time()-start_time}.')
        return ans

    def joint_inter_optimizer(self, prefix=''):
        self.model.eval()
        self.G_io.to(self.device)
        # if torch.is_tensor(input_data[0]):
        #     input_data = [input_data]

        x_i_hat = self.images
        x_t_hat = self.text_embeds

        self.text_optimizers = [None for _ in range(self.config['restarts'])]

        res = []

        if self.generative_model_name == 'stylegan2_io' or self.config['start_layer'] > 0:
            self.config['KLD'] = 0

        logger.info("-------------Start intermidiate space search---------------")
        best_layer_img = None
        best_layer_label = None
        best_layer_score = {'opt':np.inf}
        best_layer_txt_restart = 0   # B40 (set with the first layer: its score is finite)
        res = [[prefix + f'layer{i}', None, {'opt':-1}, None] for i in range(len(self.config["steps"]))]

        for i, steps in enumerate(self.config["steps"]):
            begin_layer = i + self.config['start_layer']

            if begin_layer > self.config['end_layer']:
                raise Exception('Attemping to go after end layer')
            if self.generative_model_name == 'stylegan2_io':
                x_i_hat, x_t_hat = self.invert_stylegan2(self.dummy_z_io, x_t_hat, begin_layer, range(5 + 2 *begin_layer), int(steps), i)
            elif self.generative_model_name == 'BigGAN':
                x_i_hat, x_t_hat = self.invert_biggan(self.dummy_z_io, x_t_hat, begin_layer, int(steps), i)
                self.config['KLD'] = 0

            stats = {}
            optimal_z, stats['opt'], opt_img, _, _ = self.choose_optimal(x_i_hat, x_t_hat, self.dummy_z_io, indices=self.config['img_indices'])
            optimal_z, _, _, _, opt_label = self.choose_optimal(x_i_hat, x_t_hat, self.dummy_z_io, indices=self.config['txt_indices'])
            txt_restart = self.last_optimal_index   # B40: the restart opt_label comes from

            if stats['opt'] < best_layer_score['opt']:  #save the best layer output
                # best_layer_name = 'Best_' + prefix + 'output' 
                # best_layer_num = i
                best_layer_img = opt_img.detach().clone()
                best_layer_score = dict(stats)
                best_layer_label = opt_label.detach().clone() if opt_label is not None else None
                best_layer_txt_restart = txt_restart

            res[i] = [prefix + f'layer{i}', opt_img.detach().clone(), stats, opt_label.detach().clone() if opt_label is not None else None]
            res.append(['Best_' + prefix + 'first_' + str(i) + '_layer' , best_layer_img, best_layer_score, best_layer_label])

        if self._es is not None:   # B38: the result at the convergence points, next to the per-layer ones
            entry = converged_entry(self, self._es, prefix + 'es_converged', x_i_hat, x_t_hat,
                                    self.config['img_indices'], self.config['txt_indices'])
            if entry is not None:
                res.insert(0, entry)   # first: the run loop takes the text metrics from the LAST entry
        if self._tc is not None:   # B40: the last entry is Best_..._layer: the text of the best layer's chosen restart
            DataHolder().set('label_convergence_metrics', self._tc.reported(best_layer_txt_restart))
        return res

    def invert_biggan(self, dummy_z, labels, start_layer, steps, index):

        data_holder = DataHolder()
        
        logger.info("The start_layer:{}".format(start_layer))
        logger.info(f"Running round {index + 1} / {len(self.config['steps'])} of GIFD.")

        # B07 (Phase 2): text steps already run = the sum of the EARLIER layers' steps (legacy used index * steps, the
        # current layer's count times its index: wrong whenever the DCBA steps differ per layer, e.g. gaussian).
        txt_done = sum(int(s) for s in self.config['steps'][:index])
        img_total = sum(int(s) for s in self.config['steps'])   # F1/F2: the image budget T of the step context
        text_recon_completed = txt_done >= self.txt_max_iterations

        learning_rate = self.config['lr_io'][index]
        if index == 0:   # B06: the Adam below is built with img_lr, but every step overwrites it from lr_io
            logger.info(f"[B06] GAN path: image lr per layer = lr_io[layer] with the get_lr schedule; "
                        f"img_lr={self.config.get('img_lr')} is not used here")

        _x = [None for _ in range(self.config['restarts'])]

        es = self._es   # B38 (None = the pre-B38 loop)
        if es is not None:
            # the text never gets more steps than the image loop has (decision 2026-12-07): stopping only saves
            txt_cap = min(self.txt_max_iterations, sum(int(s) for s in self.config['steps']))
            last_layer = index == len(self.config['steps']) - 1
            dm, ds = self.mean_std

        self.G_io.start_layer = start_layer

        for trial in range(self.config['restarts']):

            self.G_io.start_layer = start_layer

            ys_lr = self.config.get('ys_lr', 0.0)   # class_init option 2: > 0 = the class logits' own Adam group
            ys_group = start_layer == 0 and self.config['init_ys'] == 'optim' and ys_lr > 0
            if start_layer == 0:
                optim_param = [dummy_z[trial]]
                if self.config['init_ys'] == 'optim':
                    self.ys[trial].requires_grad = True
                    if not ys_group:
                        optim_param.append(self.ys[trial])
                ps = SphericalOptimizer([dummy_z[trial]])  #pgd
                self.count_trainable_params(G=self.G_io, z=dummy_z[0])
            else:
                self.ys[trial].requires_grad = False
                self.gen_outs[trial][-1].requires_grad = True     
                self.count_trainable_params(G=self.G_io, z=self.gen_outs[trial][-1])
                optim_param =  [self.gen_outs[trial][-1]]
                prev_gen_out = torch.ones(self.gen_outs[trial][-1].shape, device=self.gen_outs[trial][-1].device) * self.gen_outs[trial][-1]
            
            labels[trial].requires_grad = True
            labels_opt = labels[trial]
            labels_opt.requires_grad = True

            shared_recon = self.config['joint_shared_recon']
            if shared_recon:
                # B04/B05 (Phase 2): the text closure matches against the CURRENT GAN image (detached, read below);
                # the text optimiser owns the caption only.
                img_for_text_opt = None
                optim_param_text = [labels_opt]
            else:
                # legacy: a separately optimised copy of the random init image stands in for the image
                img_for_text_opt = self.images.detach().clone()[trial]
                img_for_text_opt.requires_grad = True
                optim_param_text = [labels_opt, img_for_text_opt]

            for param in optim_param:
                param.requires_grad = True
                #optim_param_text.append(param.detach())

            #txt_for_img_opt = labels_opt.detach().clone()
            #txt_for_img_opt.requires_grad = True
            #optim_param.append(txt_for_img_opt)

            logger.info(f"Total number of trainable parameters: {self.n_trainable}")

            optimizer = torch.optim.Adam(optim_param, lr=self.config['img_lr'])
            if ys_group:
                optimizer.add_param_group({'params': [self.ys[trial]], 'lr': ys_lr})

            if self.text_optimizers[trial] is None:
                self.text_optimizers[trial] = torch.optim.Adam(optim_param_text, lr=self.config['txt_lr'])
            else:
                self.text_optimizers[trial].param_groups[0]['params'] = optim_param_text

            text_optimizer = self.text_optimizers[trial]

            run_steps = steps
            if es is not None:   # B38
                if es.image_done[trial]:
                    run_steps = 0   # the image search has stopped: this layer only passes the latent through
                else:
                    es.mon[trial]['img'].new_segment(index)
                    es.mon[trial]['txt'].new_segment(index)   # the text is matched against a new image layer
                es.mon[trial]['txt'].segment = index

                def es_text_step(text_losses):
                    """B38: one text step against the current image (its own stop rule); None when none ran."""
                    m = es.mon[trial]['txt']
                    if m.stopped or self.config['txt_recon_method'] != 'GAN_free':
                        return None
                    if m.steps >= txt_cap:
                        m.stop('budget')
                        return None
                    self.__dict__.setdefault('_step_ctx', {})['txt'] = (m.steps, txt_cap, index, trial)   # F1/F2
                    text_closure = self._gradient_closure(text_optimizer, _x[trial].detach(), self.input_data, labels_opt, text_losses, indices=self.config['txt_indices'], modality=self.modality, side='txt')
                    loss = text_closure()
                    text_optimizer.step()
                    if es.observe(self, trial, 'txt', lambda: labels_opt.detach().clone(), layer=index):
                        moving = not es.image_done[trial]   # the text may stop only once the image search ended
                        stop_txt = es.stops_on('txt', gan_image_moving=moving)
                        es.note_plateau(trial, 'txt', 'stop' if stop_txt else es.idle_action('txt'), layer=index)
                        if stop_txt:
                            m.stop('plateau')
                    if self._tc is not None:   # B40: after every text step (m.steps - 1 = cumulative text step index)
                        self._tc.observe(trial, m.steps - 1, labels_opt)
                    if m.steps >= txt_cap:
                        m.stop('budget')
                    return loss

            # logger.info("_invert z:{}".format(z.shape))
            pbar = tqdm(range(run_steps))
            # self.match_min = np.inf
            
            # c = torch.nn.functional.one_hot(self.labels, num_classes = self.fl_setting['num_classes']).to(self.input_gradient[0].device)


            #log ys arg max index
            if start_layer == 0 and self.config['init_ys'] == 'optim':
                logger.info(f"[start] ys arg max index of trial {trial}: {self.ys[trial].detach().clone().argmax(dim=1).cpu().numpy()}")

            tau_end = self.config.get('ys_tau_end', 1.0)   # class_init option 2: softmax temperature over layer 0
            if run_steps == 0:   # B39: a 0-step layer only passes the current latent / ys through the generator once
                ys_for_gen = (class_init.class_probs(self.ys[trial], tau_end).to(self.device)
                              if start_layer == 0 and self.config['init_ys'] == 'optim' else self.ys[trial])
                with torch.no_grad():
                    _x[trial] = self.gen_dummy_data(self.G_io, self.config['generative_model'], dummy_z[trial],
                                                    gen_outs=self.gen_outs[trial], ys=ys_for_gen, start_layer=start_layer)

            for current_step in pbar:
                # img_gen = self.generator(z, c.float(), 1)
                lr = self.get_lr(current_step / steps, learning_rate)
                # optimizer = torch.optim.Adam([optim_param[0][select_idx]], lr=learning_rate)
                optimizer.param_groups[0]['lr'] = lr
                if ys_group:
                    optimizer.param_groups[1]['lr'] = self.get_lr(current_step / steps, ys_lr)

                if start_layer == 0 and self.config['init_ys'] == 'optim':
                    # make the ys a 1 -hot vector for generation
                    ys_for_gen = class_init.class_probs(self.ys[trial], class_init.tau_at(current_step, steps, tau_end)).to(self.device)
                else:
                    ys_for_gen = self.ys[trial]

                _x[trial] = self.gen_dummy_data(self.G_io, self.config['generative_model'], dummy_z[trial], gen_outs=self.gen_outs[trial], ys=ys_for_gen, start_layer=start_layer) 
                losses = [0, 0, 0, 0, 0, 0, 0] # tv, bn, img_norm, group_lazy, KLD, patch, CLIP
                text_losses = [0, 0, 0, 0, 0, 0, 0] # tv, bn, img_norm, group_lazy, KLD, patch, CLIP
                optimizer.zero_grad()
                text_optimizer.zero_grad()
                self.dummy_z = dummy_z[trial]

                self.__dict__.setdefault('_step_ctx', {})['img'] = (txt_done + current_step, img_total, index, trial)   # F1/F2
                closure = self._gradient_closure(optimizer, _x[trial], self.input_data, labels_opt.detach(), losses, indices=self.config['img_indices'], modality=self.modality, side='img')
                rec_loss = closure()

                optimizer.step()

                if self.project and start_layer == 0:
                    ps.step()   

                if start_layer != 0 and self.config['do_project_gen_out']:
                    if self.config['max_radius_gen_out'][index] > 0:
                        deviation = project_onto_l1_ball(self.gen_outs[trial][-1] - prev_gen_out,
                                                        self.config['max_radius_gen_out'][index])
                        self.gen_outs[trial][-1].data = (prev_gen_out + deviation).data

                if es is not None:   # B38: the image this step matched (= the layer's result if it ended here)
                    img_plateau = es.observe(self, trial, 'img', lambda: torch.max(torch.min(_x[trial].detach().clone(), (1 - dm) / ds), -dm / ds), layer=index)
                    ran = es_text_step(text_losses)
                    text_rec_loss = ran if ran is not None else torch.tensor(0.0)
                    txt_it = es.mon[trial]['txt'].steps - 1
                    if ran is not None and self.config['save_intermediate_at_txt'] > 0 and txt_it % self.config['save_intermediate_at_txt'] == 0:
                        logger.info(f'Saving/logging intermediate TXT at iteration {txt_it}...')
                        for num_txt in range(self.num_images):
                            recon_sentence, tokens = de_embed_text(labels_opt[num_txt], bert_embedding=data_holder.get('bert_embedding'), tokenizer=data_holder.get('bert_tokenizer'))
                            logger.info(f'Recon Sentence : {recon_sentence}')
                    pbar.set_description(f" Rec. loss: {rec_loss.item():7.4f} | CLIP: {losses[6]:7.4f} || Text. loss: {text_rec_loss.item():7.4f} | CLIP: {text_losses[6]:7.4f} ")
                    if img_plateau:
                        m = es.mon[trial]['img']
                        if not es.stops_on('img'):
                            es.note_plateau(trial, 'img', es.idle_action('img'), layer=index)
                        elif m.conv_step is not None or last_layer:   # converged earlier, or nothing left: stop
                            es.note_plateau(trial, 'img', 'stop image search', layer=index)
                            m.stop('plateau')
                            es.image_done[trial] = True
                            break
                        else:                                          # not converged: try the next layer
                            es.note_plateau(trial, 'img', 'next layer', layer=index)
                            break
                    continue

                # B07: running text step count; `<` gives exactly txt_max_iterations steps (legacy `>=` gave one more)
                if txt_done + current_step < self.txt_max_iterations and self.config['txt_recon_method'] == 'GAN_free':
                    img_for_text = _x[trial].detach() if shared_recon else img_for_text_opt
                    self.__dict__.setdefault('_step_ctx', {})['txt'] = (txt_done + current_step, min(self.txt_max_iterations, img_total), index, trial)   # F1/F2
                    text_closure = self._gradient_closure(text_optimizer, img_for_text, self.input_data, labels_opt, text_losses, indices=self.config['txt_indices'], modality=self.modality, side='txt')
                    text_rec_loss = text_closure()

                    text_optimizer.step()
                    if self._tc is not None:   # B40: after every text step (cumulative text step index)
                        self._tc.observe(trial, txt_done + current_step, labels_opt)
                else:
                    text_rec_loss = torch.tensor(0.0)
                    if not text_recon_completed:
                        logger.info("Text reconstruction for this step is skipped.")
                        text_recon_completed = True

                if self.config['save_intermediate_at_txt'] > 0 and ((txt_done + current_step) % self.config['save_intermediate_at_txt'] == 0):   # B07
                    logger.info(f'Saving/logging intermediate TXT at iteration {(txt_done + current_step)}...')
                    for num_txt in range(self.num_images):
                        recon_sentence, tokens = de_embed_text(labels_opt[num_txt], bert_embedding=data_holder.get('bert_embedding'), tokenizer=data_holder.get('bert_tokenizer'))
                        logger.info(f'Recon Sentence : {recon_sentence}')

                pbar.set_description(
                    (
                        f" Rec. loss: {rec_loss.item():7.4f} | tv: {losses[0]:7.4f} | KLD: {losses[4]:7.4f} | ImageNorm: {losses[2]:7.4f} | CLIP: {losses[6]:7.4f} || Text. loss: {text_rec_loss.item():7.4f} | CLIP: {text_losses[6]:7.4f} "
                    )
                )

            with torch.no_grad():
                # if torch.cuda.device_count() > 1:
                #     self.G_io = deepcopy(self.G)
                    # self.G_io.start_layer = start_layer
                self.G_io.end_layer = start_layer + 1
                    # self.G_io = nn.DataParallel(self.G_io)
                    # self.G_io.to(self.device)
                intermediate_out, new_ys = self.G_io(self.gen_outs[trial][-1], ys_for_gen.float(), 1)   if start_layer > 0 else self.G_io(dummy_z[trial], ys_for_gen.float(), 1)
                self.gen_outs[trial].append(intermediate_out)
                ys_for_log = self.ys[trial].argmax(dim=1).detach().clone().cpu().numpy()
                if start_layer == 0 and self.class_init_report is not None:   # the class frozen into layers 1+
                    self.class_init_report['restarts'][trial] = class_init.layer0_record(ys_for_gen)
                self.ys[trial] = new_ys
                self.G_io.end_layer = self.config['end_layer']
                # self.G_io = nn.DataParallel(self.G_io)
            # if self.image_project:
            dm, ds = self.mean_std  
            with torch.no_grad():
                # Project into image space
                _x[trial].data = torch.max(torch.min(_x[trial], (1 - dm) / ds), -dm / ds)
                _x[trial].data = torch.max(torch.min(_x[trial], (1 - dm) / ds), -dm / ds)

            if es is not None:   # B38
                if last_layer and not es.image_done[trial]:   # the last layer ran out: the image budget is spent
                    es.mon[trial]['img'].stop('budget')
                    es.image_done[trial] = True
                if es.image_done[trial]:   # the text continues alone against the frozen image, to its own stop
                    tail_losses = [0, 0, 0, 0, 0, 0, 0]
                    while es_text_step(tail_losses) is not None:
                        pass

            #log ys arg max index
            if start_layer == 0 and self.config['init_ys'] == 'optim':
                logger.info(f"[end] ys arg max index of trial {trial}: {ys_for_log}")

        return _x, labels

    def joint_reconstructor(self):
        self.model.eval()

        #initialize data holder
        data_holder = DataHolder()
        
        self.max_iterations

        x_i_hat = self.images
        x_t_hat = self.text_embeds

        # log txt and img indices
        logger.info(f"Image indices used for reconstruction: {self.config.get('img_indices')}")
        logger.info(f"Text indices used for reconstruction: {self.config.get('txt_indices')}")

        try:

            # TODO : add scheduler if needed
            image_optimizer = [None for _ in range(self.config['restarts'])]
            image_scheduler = [None for _ in range(self.config['restarts'])]

            text_optimizer = [None for _ in range(self.config['restarts'])]
            text_scheduler = [None for _ in range(self.config['restarts'])]

            # initialize label convergence metrics for text
            label_convergence_metrics = [{
                'length_infered': False,
                'perfect_match': False,
                'length_iter': -1,
                'perf_iter': -1,
                'inferred_length': -1,
                'true_length': get_true_length(data_holder.get('ground_truth_text')[nn].unsqueeze(0), tokenizer=data_holder.get('bert_tokenizer'))
            } for nn in range(self.num_images)]
            
            # send generator into GPU        
            if self.G:
                    self.G.to(self.device)


            dm, ds = self.mean_std
            early_stopping = False

            x_i_hat_to_opt = [None for _ in range(self.config['restarts'])]
            x_t_hat_to_opt = [None for _ in range(self.config['restarts'])]


            for trial in range(self.config['restarts']):
                x_i_hat_to_opt[trial] = x_i_hat[trial]
                x_t_hat_to_opt[trial] = x_t_hat[trial]
                x_i_hat_to_opt[trial].requires_grad = True
                x_t_hat_to_opt[trial].requires_grad = True

                # initialize optimizers
                if self.config['joint_shared_recon']:   # B05 (Phase 2): each optimiser owns its own modality only
                    image_optimizer[trial] = torch.optim.Adam([x_i_hat_to_opt[trial]], lr=self.config['img_lr'])
                    text_optimizer[trial] = torch.optim.Adam([x_t_hat_to_opt[trial]], lr=self.config['txt_lr'])
                else:                                   # legacy: both own both (each modality stepped twice)
                    image_optimizer[trial] = torch.optim.Adam([x_i_hat_to_opt[trial], x_t_hat_to_opt[trial]], lr=self.config['img_lr'])
                    text_optimizer[trial] = torch.optim.Adam([x_i_hat_to_opt[trial], x_t_hat_to_opt[trial]], lr=self.config['txt_lr'])

                if self.config['lr_decay'] and not self.config['optim'] == 'CMA-ES':
                    image_scheduler[trial] = torch.optim.lr_scheduler.MultiStepLR(image_optimizer[trial],
                        milestones=[self.max_iterations // 2.667, self.max_iterations // 1.6, self.max_iterations // 1.142], gamma=0.1)   # 3/8 5/8 7/8
                    text_scheduler[trial] = torch.optim.lr_scheduler.MultiStepLR(text_optimizer[trial],
                        milestones=[self.max_iterations // 2.667, self.max_iterations // 1.6, self.max_iterations // 1.142], gamma=0.1)   # 3/8 5/8 7/8

            for iteration in range(self.max_iterations):
                for trial in range(self.config['restarts']):

                    # tv, bn, img_norm, group_lazy, KLD, patch, CLIP
                    image_losses = [0, 0, 0, 0, 0, 0, 0]
                    text_losses = [0, 0, 0, 0, 0, 0, 0]

                    if self.G:
                        dummy_z_trial = self.dummy_z_global[trial]

                        if self.generative_model_name in ['stylegan2','stylegan2-ada','stylegan2-ada-untrained']:
                            x_i_hat_to_opt[trial] = self.gen_dummy_data(self.G_synthesis, self.generative_model_name, dummy_z_trial)

                        elif self.generative_model_name in ['stylegan2_io']:
                            x_i_hat_to_opt[trial] = self.gen_dummy_data(self.G, self.generative_model_name, dummy_z_trial, noise=self.noises[trial])

                        elif self.generative_model_name in ['BigGAN']:  #For gias over BigGAN
                            x_i_hat_to_opt[trial] = self.gen_dummy_data(self.G, self.generative_model_name, dummy_z_trial, ys=self.ys[trial])
                        else:
                            x_i_hat_to_opt[trial] = self.gen_dummy_data(self.G, self.generative_model_name, dummy_z_trial)
                        self.dummy_z = dummy_z_trial
                        
                    else:
                        self.dummy_z = None
    
                    shared_recon = self.config['joint_shared_recon']   # B05: the other modality is read detached
                    es = self._es   # B38 (None = the pre-B38 loop): a stopped side is frozen, the other goes on
                    if self.config['img_recon_method'] == 'GAN_free' and iteration < self.img_max_iterations and (es is None or not es.mon[trial]['img'].stopped):
                        txt_for_img = x_t_hat_to_opt[trial].detach() if shared_recon else x_t_hat_to_opt[trial]
                        self.__dict__.setdefault('_step_ctx', {})['img'] = (iteration, self.img_max_iterations, None, trial)   # F1/F2
                        image_closure = self._gradient_closure(image_optimizer[trial], x_i_hat_to_opt[trial], self.input_data, txt_for_img, image_losses, indices=self.config.get('img_indices'), modality='img', side='img')
                        image_rec_loss = image_optimizer[trial].step(image_closure)
                        image_rec_loss = image_rec_loss.item()
                        if es is not None:   # snapshot = the image as returned had the run ended at this step
                            if es.observe(self, trial, 'img', lambda: torch.max(torch.min(x_i_hat_to_opt[trial].detach().clone(), (1 - dm) / ds), -dm / ds)):
                                es.note_plateau(trial, 'img', 'stop' if es.stops_on('img') else es.idle_action('img'))
                                if es.stops_on('img'):
                                    es.mon[trial]['img'].stop('plateau')
                            if iteration == self.img_max_iterations - 1:
                                es.mon[trial]['img'].stop('budget')

                    if self.config['txt_recon_method'] == 'GAN_free' and iteration < self.txt_max_iterations and (es is None or not es.mon[trial]['txt'].stopped):
                        img_for_txt = x_i_hat_to_opt[trial].detach() if shared_recon else x_i_hat_to_opt[trial]
                        self.__dict__.setdefault('_step_ctx', {})['txt'] = (iteration, self.txt_max_iterations, None, trial)   # F1/F2
                        text_closure = self._gradient_closure(text_optimizer[trial], img_for_txt, self.input_data, x_t_hat_to_opt[trial], text_losses, indices=self.config.get('txt_indices'), modality='txt', side='txt')
                        text_rec_loss = text_optimizer[trial].step(text_closure)
                        text_rec_loss = text_rec_loss.item()
                        if es is not None:
                            if es.observe(self, trial, 'txt', lambda: x_t_hat_to_opt[trial].detach().clone()):
                                es.note_plateau(trial, 'txt', 'stop' if es.stops_on('txt') else es.idle_action('txt'))
                                if es.stops_on('txt'):
                                    es.mon[trial]['txt'].stop('plateau')
                            if iteration == self.txt_max_iterations - 1:
                                es.mon[trial]['txt'].stop('budget')
                        if self._tc is not None:   # B40: after every text step, per restart
                            self._tc.observe(trial, iteration, x_t_hat_to_opt[trial])
                            if self.config['stop_at_text_perf_match'] and self._tc.all_perfect():
                                logger.info("Perfect text match achieved, stopping optimization.")
                                early_stopping = True

                    if self.config['lr_decay'] and not self.config['optim'] == 'CMA-ES':
                        image_scheduler[trial].step()
                        text_scheduler[trial].step()

                    with torch.no_grad():
                        if self.config['save_intermediate_at_img'] > 0 and (iteration % self.config['save_intermediate_at_img'] == 0):
                            logger.info(f'Saving intermediate IMG at iteration {iteration}...')
                            for num_img in range(self.num_images):
                                dir_path = os.path.join(data_holder.get('save_dir'), f'{num_img}/')
                                os.makedirs(dir_path, exist_ok=True)
                                torchvision.utils.save_image(torch.clamp(x_i_hat_to_opt[trial].detach().clone() * ds + dm, 0, 1)[num_img:num_img + 1, ...], os.path.join(dir_path, f'{num_img}_trial_{trial}_it_{iteration}.png'))
                        if self.config['save_intermediate_at_txt'] > 0 and (iteration % self.config['save_intermediate_at_txt'] == 0):
                            logger.info(f'Saving intermediate TXT at iteration {iteration}...')
                            for num_txt in range(self.num_images):
                                recon_sentence, tokens = de_embed_text(x_t_hat_to_opt[trial][num_txt], bert_embedding=data_holder.get('bert_embedding'), tokenizer=data_holder.get('bert_tokenizer'))
                                logger.info(f'Recon Sentence : {recon_sentence}')
                                dir_path = os.path.join(data_holder.get('save_dir'), f'{num_txt}/')
                                os.makedirs(dir_path, exist_ok=True)
                                with open(os.path.join(dir_path, f'{num_txt}_trial_{trial}_it_{iteration}.txt'), 'w') as f:
                                    f.write(recon_sentence)

                        if (iteration + 1 == self.max_iterations) or iteration % save_interval == 0:
                            logger.info(f'It: {iteration}. Image Rec. loss: {image_rec_loss:2.4f} | tv: {image_losses[0]:7.4f} | bn: {image_losses[1]:7.4f} | ImageNorm: {image_losses[2]:7.4f} | gr: {image_losses[3]:7.4f} | kld: {image_losses[4]:7.4f} | patch: {image_losses[5]:7.4f} | CLIP: {image_losses[6]:7.4f} ')
                            logger.info(f'It: {iteration}. Text Rec. loss: {text_rec_loss:2.4f} | CLIP: {text_losses[6]:7.4f} ')
                            if self.config['z_norm'] > 0:
                                logger.info(torch.norm(dummy_z[trial], 2).item())

                        x_i_hat_to_opt[trial].data = torch.max(torch.min(x_i_hat_to_opt[trial], (1 - dm) / ds), -dm / ds)
                        x_t_hat_to_opt[trial].data = x_t_hat_to_opt[trial]
                        x_i_hat[trial] = x_i_hat_to_opt[trial]
                        x_t_hat[trial] = x_t_hat_to_opt[trial]
                        
                        # check length convergence and perfect match convergence for text
                        # (B40: the pre-fix record, text_convergence='legacy'; 'reported' = self._tc above)
                        if self.config.get('text_convergence', 'legacy') == 'legacy' and (self.config['model'] == 'FedCola_IMG_TXT' or self.config['model'] == 'FedCola_TXT') and self.config['init_text'] != 'ground_truth' and iteration % 50 == 0:
                            cap_opt = x_t_hat_to_opt[trial].detach().clone()
                            for num_img in range(self.num_images):
                                if not label_convergence_metrics[num_img]['length_infered']:
                                    inferred_length, is_length_correct = infer_label_length_convergence(cap_opt[num_img], bert_embedding=data_holder.get('bert_embedding'), tokenizer=data_holder.get('bert_tokenizer'), true_length=label_convergence_metrics[num_img]['true_length'])
                                    if inferred_length > 0:
                                        label_convergence_metrics[num_img]['length_infered'] = is_length_correct
                                        label_convergence_metrics[num_img]['length_iter'] = iteration
                                        label_convergence_metrics[num_img]['inferred_length'] = inferred_length
                                        logger.info(f"Trial {trial}: Length inferred at iteration {iteration}, correct: {is_length_correct}")
                                if not label_convergence_metrics[num_img]['perfect_match']:
                                    is_perfect = infer_label_perfect_match(cap_opt[num_img], bert_embedding=data_holder.get('bert_embedding'), tokenizer=data_holder.get('bert_tokenizer'), ground_truth_text_token_ids=data_holder.get('ground_truth_text')[num_img])
                                    if is_perfect:
                                        label_convergence_metrics[num_img]['perfect_match'] = True
                                        label_convergence_metrics[num_img]['perf_iter'] = iteration
                                        logger.info(f"Trial {trial}: Perfect match achieved at iteration {iteration}")
                            data_holder.set('label_convergence_metrics', label_convergence_metrics)
                            # stop condition if any perfect matched trial achieved for all num images
                            if self.config['stop_at_text_perf_match']:
                                all_perf_matched = all([label_convergence_metrics[num_img]['perfect_match'] for num_img in range(self.num_images)])
                                if all_perf_matched:
                                    logger.info("Perfect text match achieved, stopping optimization.")
                                    early_stopping = True

                    if early_stopping:
                        break

                if early_stopping:
                    break

                if self._es is not None and all(m.stopped for sides in self._es.mon for m in sides.values()):
                    logger.info(f"[B38] every optimiser has stopped: joint loop ends after iteration {iteration}")
                    break

                if iteration == self.img_max_iterations -1:
                    self.image_recon_done = True
                    logger.info("=== Image reconstruction iterations maxed out ===")
                if iteration == self.txt_max_iterations -1:
                    self.text_recon_done = True
                    logger.info("=== Text reconstruction iterations maxed out ===")
                

        except KeyboardInterrupt:
            logger.info(f'Recovery interrupted manually in iteration {iteration}!')
            pass

        if self.G:
            self.G.to("cpu")

        return x_i_hat, x_t_hat

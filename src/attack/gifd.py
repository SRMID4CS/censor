"""GIFD on BigGAN: latent / class init, intermediate-layer search, the per-layer optimiser, best-of choice.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""
import logging

import math
from copy import deepcopy

import numpy as np
import torch
from tqdm import tqdm

from inversefed.utils import project_onto_l1_ball

from src.attack.resize import area_resize   # Phase 2 (B33): deterministic area resize on CUDA

logger = logging.getLogger("inversefed.reconstruction_algorithms")  # the same logger object as before the move


class SphericalOptimizer():
    def __init__(self, params):
        self.params = params
        with torch.no_grad():
            self.radii = {param: (param.pow(2).sum(tuple(range(2,param.ndim)), keepdim=True)+1e-9).sqrt() for param in params}      #sum输入的维度可以是tuple，代表依次对当前tensor的这些维度进行求和。
    @torch.no_grad()
    def step(self, closure=None):
        for param in self.params:
            param.data.div_((param.pow(2).sum(tuple(range(2,param.ndim)), keepdim=True)+1e-9).sqrt())
            param.mul_(self.radii[param])


class GIFDMixin:
    """Generator-side search used by GradientReconstructor (unimodal GIFD); the joint reconstructor overrides invert_biggan in src/attack/joint.py."""

    def init_dummy_z(self, G, generative_model_name, num_images):
        if self.initial_z is not None:
            dummy_z = self.initial_z.clone().unsqueeze(0) \
                .expand(num_images, self.initial_z.shape[0], self.initial_z.shape[1]) \
                .to(self.device).requires_grad_(True)
        elif generative_model_name.startswith('stylegan2-ada'):
            dummy_z = torch.randn(num_images, 512).to(self.device)
            dummy_z = G.mapping(dummy_z, None, truncation_psi=0.5, truncation_cutoff=8)
            dummy_z = dummy_z.detach().requires_grad_(True)
        elif generative_model_name == 'stylegan2':
            dummy_z = torch.randn(num_images, 512).to(self.device)
            if self.config['gen_dataset'].startswith('I'):
                num_latent_layers = 16
            else:
                num_latent_layers = 18
            dummy_z = self.G_mapping(dummy_z).unsqueeze(1).expand(num_images, num_latent_layers, 512).detach().clone().to(self.device).requires_grad_(True)
            #The author took traing noise into consideration.
            # dummy_noise = G.static_noise(trainable=True)
        #Here we don't map z into w.
        elif generative_model_name == "stylegan2_io":
            dummy_z = torch.randn(
                        (num_images, 18, 512),   # 图片张数 x 层数 x 维度    这里之所以有18个隐向量，是因为它允许18层的w出现偏离。
                        dtype=torch.float,
                        requires_grad=True, device='cuda')
            dummy_z = self.mpl(dummy_z).detach().clone().requires_grad_(True)
            # logger.info(dummy_z.requires_grad)
        elif generative_model_name == 'BigGAN':
            dummy_z = torch.randn(num_images, G.config.z_dim).to(self.device).requires_grad_(True)  # step 6h: was 128
        elif generative_model_name in ['DCGAN', 'DCGAN-untrained']:
            dummy_z = torch.randn(num_images, 100, 1, 1).to(self.device).requires_grad_(True)
        return dummy_z

    def gen_dummy_data(self, G, generative_model_name, dummy_z, gen_outs=[None], noise=None, ys=None, img_size=-1, start_layer = 0):
        if not torch.is_tensor(dummy_z):  # CMA-ES
            # dummy_z = [torch.Tensor(z).to(self.device) for z in dummy_z]
            dummy_z = torch.Tensor(dummy_z).to(self.device)
        running_device = dummy_z.device
        if generative_model_name.startswith('stylegan2-ada'):
            # @click.option('--noise-mode', help='Noise mode', type=click.Choice(['const', 'random', 'none']), default='const', show_default=True)
            dummy_data = G(dummy_z, noise_mode='random')
        elif generative_model_name.startswith('stylegan2'):
            if generative_model_name.endswith('io'):  #gen_outs=None when searching the latent space.
                if self.config['optim'] == 'CMA-ES':
                    with torch.no_grad():
                        dummy_data, _ = G([dummy_z.float()], input_is_latent=True, noise=noise, layer_in=gen_outs[-1])
                else:
                    dummy_data, _ = G([dummy_z.float()], input_is_latent=True, noise=noise, layer_in=gen_outs[-1])
            else:
                dummy_data = G(dummy_z)
            if self.config['gen_dataset'].startswith('I'):
                kernel_size = 512 // self.image_size
            else:
                kernel_size = 1024 // self.image_size
            #dummy_data = torch.nn.functional.avg_pool2d(dummy_data, kernel_size)
            dummy_data = area_resize(dummy_data, (self.image_size, self.image_size))   # B33: deterministic on CUDA
        elif generative_model_name in ['BigGAN']:
            if self.config['optim'] == 'CMA-ES':
                with torch.no_grad(): 
                    dummy_z = dummy_z.tanh()
                    dummy_data, _ = G(dummy_z, ys.float(), 1) if G.start_layer == 0 else G(gen_outs[-1], ys.float(), 1)
            else:
                # logger.info("start layer:{} end_layer:{} ys:{} dummy_z's size:{}".format(start_layer, ys.shape, dummy_z.shape))
                dummy_data, _ = G(dummy_z, ys.float(), 1) if start_layer == 0 else G(gen_outs[-1], ys.float(), 1)
                # logger.info("dummy_data:{}".format(dummy_data.shape))
                # exit()
            dummy_data = area_resize(dummy_data, (self.image_size, self.image_size))   # B33: deterministic on CUDA

        elif generative_model_name in ['stylegan2-ada-z']:
            dummy_data = G(dummy_z, None, truncation_psi=0.5, truncation_cutoff=8)
        elif generative_model_name in ['DCGAN', 'DCGAN-untrained']:
            dummy_data = G(dummy_z)
        
        dm, ds = self.mean_std
        dm, ds = dm.to(running_device), ds.to(running_device)

        dummy_data = (dummy_data + 1) / 2
        dummy_data = (dummy_data - dm) / ds
        
        return dummy_data

    def count_trainable_params(self, G=None, z=None , x=None, noise=None):
        n_z, n_G, n_x, n_noise = 0,0,0,0
        if G:
            n_z = torch.numel(z) / self.num_images if z.requires_grad else 0    # single image parameter
            logger.info(f"z: {n_z}")
            if noise:
                for item in noise:
                    n_noise += torch.numel(item) / self.num_images if item.requires_grad else 0 
                logger.info(f"noise:{n_noise}")
            n_G += sum(layer.numel() for layer in G.parameters() if layer.requires_grad)
            logger.info(f"G: {n_G}")
        else:
            n_x = torch.numel(x) /self.num_images if x.requires_grad else 0
            logger.info(f"x: {n_x}")
        self.n_trainable = n_z + n_G + n_x + n_noise

    def init_var(self, labels):
        if self.generative_model_name in ['stylegan2_io']:
            if not self.initial_noises[0]:  #Need noises
                noises_single = self.G.make_noise(self.num_images)
                logger.info(f"Length of noises:{len(noises_single)}")
                noises = []
                for noise in noises_single:    
                    noises.append(noise.normal_().to(self.device))   
                self.initial_noises = [list(noises) for i in range(self.config['restarts'])]   #For stylegan2_io 
            
            self.noises = deepcopy(self.initial_noises)
        elif self.generative_model_name in ['BigGAN']:
            if labels is None or self.config['init_ys'] != 'label':
                if self.config['init_ys'] == 'rand':
                    self.ys = [torch.nn.functional.one_hot(torch.randint(0, self.G.config.num_classes, (1,)), num_classes=self.G.config.num_classes).to(self.device) for i in range(self.config['restarts'])]
                elif self.config['init_ys'] == 'optim':
                    #generate a vector to optimize classes softly but same dims as above using uniform distribution
                    self.ys = [torch.FloatTensor(1, self.G.config.num_classes).uniform_(0, 1).to(self.device) for i in range(self.config['restarts'])]
            else:
                self.ys = [torch.nn.functional.one_hot(labels, num_classes=self.G.config.num_classes).to(self.device) for i in range(self.config['restarts'])]

        self.gen_outs = [[None] for i in range(self.config['restarts'])]

    def invert_biggan(self, dummy_z, labels, start_layer, steps, index, img_size=-1):
        
        logger.info("The start_layer:{}".format(start_layer))
        logger.info(f"Running round {index + 1} / {len(self.config['steps'])} of GIFD.")


        learning_rate = self.config['lr_io'][index]

        _x = [None for _ in range(self.config['restarts'])] 
        # if torch.cuda.device_count() > 1:
        #     self.G_io = deepcopy(self.G)
        #     self.G_io.start_layer = start_layer
        #     self.G_io = nn.DataParallel(self.G_io)
        #     self.G_io.to(self.device)
        #         #start_layer is: 0 1 2 3...
        # else:
        self.G_io.start_layer = start_layer

        for trial in range(self.config['restarts']):
            # if torch.cuda.device_count() > 1:
            #     self.G_io = deepcopy(self.G)
            #     self.G_io.start_layer = start_layer
            #     self.G_io = nn.DataParallel(self.G_io)
            #     self.G_io.to(self.device)
            #     #start_layer is: 0 1 2 3...
            # else:
            self.G_io.start_layer = start_layer

            if start_layer == 0:
                optim_param = [dummy_z[trial]]
                if self.config['init_ys'] == 'optim':
                    self.ys[trial].requires_grad = True
                    optim_param.append(self.ys[trial])
                    
                ps = SphericalOptimizer([dummy_z[trial]])  #pgd
                self.count_trainable_params(G=self.G_io, z=dummy_z[0])
            else:
                self.ys[trial].requires_grad = False
                self.gen_outs[trial][-1].requires_grad = True     
                self.count_trainable_params(G=self.G_io, z=self.gen_outs[trial][-1])
                optim_param =  [self.gen_outs[trial][-1]]
                prev_gen_out = torch.ones(self.gen_outs[trial][-1].shape, device=self.gen_outs[trial][-1].device) * self.gen_outs[trial][-1]
            
            if self.config['model'] == 'FedCola_IMG_TXT' and self.config['init_text'] != 'ground_truth':
                labels[trial].requires_grad = True
                labels_opt = labels[trial]
                labels_opt.requires_grad = True
                optim_param.append(labels_opt)
            else:
                labels_opt = labels

            for param in optim_param:
                param.requires_grad = True

            logger.info(f"Total number of trainable parameters: {self.n_trainable}")

            optimizer = torch.optim.Adam(optim_param, lr=learning_rate)

            # logger.info("_invert z:{}".format(z.shape))
            pbar = tqdm(range(steps))
            # self.match_min = np.inf
            
            # c = torch.nn.functional.one_hot(self.labels, num_classes = self.fl_setting['num_classes']).to(self.input_gradient[0].device)


            #log ys arg max index
            if start_layer == 0 and self.config['init_ys'] == 'optim':
                logger.info(f"[start] ys arg max index of trial {trial}: {self.ys[trial].detach().clone().argmax(dim=1).cpu().numpy()}")
            for current_step in pbar:
                # img_gen = self.generator(z, c.float(), 1)
                lr = self.get_lr(current_step / steps, learning_rate)
                # optimizer = torch.optim.Adam([optim_param[0][select_idx]], lr=learning_rate)
                optimizer.param_groups[0]['lr'] = lr

                if start_layer == 0 and self.config['init_ys'] == 'optim':
                    # make the ys a 1 -hot vector for generation
                    ys_for_gen = torch.nn.functional.softmax(self.ys[trial], dim=-1).to(self.device)
                else:
                    ys_for_gen = self.ys[trial]

                _x[trial] = self.gen_dummy_data(self.G_io, self.config['generative_model'], dummy_z[trial], gen_outs=self.gen_outs[trial], ys=ys_for_gen, img_size=img_size, start_layer=start_layer) 
                losses = [0, 0, 0, 0, 0, 0, 0] # tv, bn, img_norm, group_lazy, KLD, patch, CLIP
                optimizer.zero_grad()
                self.dummy_z = dummy_z[trial]


                closure = self._gradient_closure(optimizer, _x[trial], self.input_data, labels_opt, losses, indices=self.config['indices'], modality=self.modality,
                                                 side=self.modality if self.modality in ('img', 'txt') else None)   # B46
                rec_loss = closure()

                optimizer.step()

                if self.project and start_layer == 0:
                    ps.step()   

                if start_layer != 0 and self.config['do_project_gen_out']:
                    if self.config['max_radius_gen_out'][index] > 0:
                        deviation = project_onto_l1_ball(self.gen_outs[trial][-1] - prev_gen_out,
                                                        self.config['max_radius_gen_out'][index])
                        self.gen_outs[trial][-1].data = (prev_gen_out + deviation).data

                pbar.set_description(
                    (
                        f" Rec. loss: {rec_loss.item():7.4f} | tv: {losses[0]:7.4f} | KLD: {losses[4]:7.4f} | ImageNorm: {losses[2]:7.4f} | CLIP: {losses[6]:7.4f}"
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
                self.ys[trial] = new_ys
                self.G_io.end_layer = self.config['end_layer']
                # self.G_io = nn.DataParallel(self.G_io)
            # if self.image_project:
            dm, ds = self.mean_std  
            with torch.no_grad():
                # Project into image space
                _x[trial].data = torch.max(torch.min(_x[trial], (1 - dm) / ds), -dm / ds)
                _x[trial].data = torch.max(torch.min(_x[trial], (1 - dm) / ds), -dm / ds)

            #log ys arg max index
            if start_layer == 0 and self.config['init_ys'] == 'optim':
                logger.info(f"[end] ys arg max index of trial {trial}: {ys_for_log}")

        return _x, labels

    def inter_optimizer(self, dummy_z, labels, img_size, dryrun=False, prefix=''):
        self.model.eval()
        self.G_io.to(self.device)
        # if torch.is_tensor(input_data[0]):
        #     input_data = [input_data]

        res = []

        if self.generative_model_name == 'stylegan2_io' or self.config['start_layer'] > 0:
            self.config['KLD'] = 0

        logger.info("-------------Start intermidiate space search---------------")
        best_layer_img = None
        best_layer_label = None
        best_layer_score = {'opt':np.inf}
        res = [[prefix + f'layer{i}', None, {'opt':-1}, None] for i in range(len(self.config["steps"]))]

        for i, steps in enumerate(self.config["steps"]):
            begin_layer = i + self.config['start_layer']

            if begin_layer > self.config['end_layer']:
                raise Exception('Attemping to go after end layer')
            if self.generative_model_name == 'stylegan2_io':
                _x, labels = self.invert_stylegan2(dummy_z, labels, begin_layer, range(5 + 2 *begin_layer), int(steps), i)
            elif self.generative_model_name == 'BigGAN':
                _x, labels = self.invert_biggan(dummy_z, labels, begin_layer, int(steps), i, img_size)
                self.config['KLD'] = 0
            #_x is not in the real image space.
            #TO DO: compute score
            stats = {}
            optimal_z, stats['opt'], opt_img, _, opt_label = self.choose_optimal(_x, labels, dummy_z, dryrun=dryrun, indices=self.config['indices'])
            if stats['opt'] < best_layer_score['opt']:  #save the best layer output
                # best_layer_name = 'Best_' + prefix + 'output' 
                # best_layer_num = i
                best_layer_img = opt_img.detach().clone()
                best_layer_score = dict(stats)
                best_layer_label = opt_label.detach().clone() if opt_label is not None else None

            res[i] = [prefix + f'layer{i}', opt_img.detach().clone(), stats, opt_label.detach().clone() if opt_label is not None else None]
            res.append(['Best_' + prefix + 'first_' + str(i) + '_layer' , best_layer_img, best_layer_score, best_layer_label])

        return res

    def choose_optimal(self, _x, labels, dummy_z=None, tol=None, dryrun=False, G=None, indices='def'):

        restarts = self.config['restarts']
        scores = torch.zeros(restarts)
        x = [None for i in range(restarts)]
        _labels = None
        if self.config['model'] == 'FedCola_IMG_TXT':
            _labels = [None for i in range(restarts)]
        # logger.info(f"choose_optimal label type:{type(labels)}")
        for trial in range(restarts):
            x[trial] = _x[trial].detach()
            if self.config['model'] == 'FedCola_IMG_TXT':
                _labels[trial] = labels[trial].detach()
                scores[trial] = self._score_trial(x[trial], self.input_data, _labels[trial], indices=indices)
            else:
                scores[trial] = self._score_trial(x[trial], self.input_data, labels, indices=indices)
            if tol is not None and scores[trial] <= tol:
                break
            if dryrun:
                break

        valid_mask = torch.isfinite(scores)
        if not torch.any(valid_mask):
            raise ValueError("All scores are invalid (NaN or Inf)")

        valid_scores = scores[valid_mask] # guard against NaN/-Inf scores?
        valid_indices = torch.arange(len(scores))[valid_mask]
        best_index_in_valid = torch.argmin(valid_scores)
        optimal_index = valid_indices[best_index_in_valid]
        self.last_optimal_index = int(optimal_index)   # B40: which restart was chosen (read by the joint loops)

        logger.info(f'Score: {scores}, Grad indices: {indices}')
        logger.info(f'Optimal result score: {scores[optimal_index]:2.4f}')


        if G:   #For GIAS
            logger.info(f'Choosing optimal G... : {optimal_index}')
            return  G[optimal_index], scores[optimal_index].item(), x[optimal_index].clone(), None, _labels[optimal_index] if _labels is not None else None
        
        
        if self.generative_model_name in ['stylegan2_io']:
            logger.info(f'Choosing optimal z and noise... : {optimal_index}')
            return dummy_z[optimal_index].detach().clone(), scores[optimal_index].item(), x[optimal_index].clone(), self.noises[optimal_index], _labels[optimal_index] if _labels is not None else None
        elif self.generative_model_name in ['BigGAN']:
            logger.info(f'Choosing optimal z and ys... : {optimal_index}')
            return dummy_z[optimal_index].detach().clone(),  scores[optimal_index].item(), x[optimal_index].clone(), self.ys[optimal_index], _labels[optimal_index] if _labels is not None else None
        elif self.generative_model_name:
            logger.info(f'Choosing optimal z... : {optimal_index}')
            return dummy_z[optimal_index].detach().clone(),  scores[optimal_index].item(), x[optimal_index].clone(), None, _labels[optimal_index] if _labels is not None else None
        else:
            logger.info(f'Choosing optimal x... : {optimal_index}')
            return None, scores[optimal_index].item(), x[optimal_index].clone(), None, _labels[optimal_index].clone() if _labels is not None else None

    def get_lr(self, t, initial_lr, rampdown=0.75, rampup=0.05):
        lr_ramp = min(1, (1 - t) / rampdown)
        lr_ramp = 0.5 - 0.5 * math.cos(lr_ramp * math.pi)
        lr_ramp = lr_ramp * min(1, t / rampup)
        return initial_lr * lr_ramp

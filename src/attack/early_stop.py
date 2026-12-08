"""B38 (Phase 2): per-optimiser early stopping for the joint attack loops (src/attack/joint.py).

One `StopMonitor` watches one optimiser: one side (image or text) of one restart. Every step it reads what the
closure observed (`ClosureMixin._gradient_closure` sets `rec._es_obs` = (matching loss, C_img, C_txt)) and records:

  convergence  its gradient confidence C_m >= theta_m for P consecutive steps. C_m is the CXGIA confidence
               (cosine of the modality's isolated gradients, src/attack/confidence.py): attacker-observable, no
               ground truth, can reach 1 since B11. Recorded with a snapshot of the reconstruction; it does not stop.
  plateau      the running best of its gradient-matching loss improved by less than delta (relative) over the last
               W steps. This is the stop (owner 2026-12-08: stop at the plateau; when convergence comes first, keep
               going until the plateau; the worst case is the fixed budget).
  exhaustion   the fixed budget, unchanged.

Image side (`early_stop_img_plateau`, default False, owner 2026-12-08 after the step-3 logging run b38_log): the image
plateau is only logged and the image runs its budget. Its loss gains come at each GIFD layer's end-of-layer anneal and
after each of IG's lr decays, which a plateau window ends before; the text's token metrics saturate early.
True = the rules below, kept for study.

GAN-path text (`early_stop_gan_txt_plateau`, default False, owner 2026-12-08 after step 4 b38_cmp): while the image
search still moves, a text plateau is only logged; the text may stop only once the image search has ended (with the
defaults, only at the image budget, so the text runs its budget too). Its per-layer "plateau" is not a real one: each
new image layer lets its matching loss fall again (CXGIA, COCO id 10: 0.0013 -> 0.0005 after a stop at 3338), and the
image matches the joint gradient, so a frozen imperfect text left a residual (image PSNR 12.62 -> 12.13). GAN-free
(IG-type) text stops as above (same quality, -32 % wall). True = stop the GAN text while the image moves.

GAN image side with early_stop_img_plateau=True (GIFD layers, decision 2026-12-07): a plateau BEFORE convergence
ends the current layer and the window restarts on the next one; a plateau AFTER convergence (or the last layer
ending) stops the image search, and the text then continues alone against the frozen image, capped at the sum of the
image steps. In either setting, while the image still moves the text window restarts at each layer: its loss is
matched against the new layer's image, which jumps. W must exceed the loss rise right after a layer change
(~10 steps; a toy W = 10 fires at the first check, b38_wiring/gan_stop*).

Flat key `early_stop`: 'none' = the pre-B38 loops (no monitoring; legacy pin), 'trace' = monitor and log the full
per-step trace, never stop (for picking theta / P / W / delta), 'stop' = monitor, log the events and stop.
"""
import logging
import math
from collections import deque

from src.attack.constants import EARLY_STOP_MODES

logger = logging.getLogger("inversefed.reconstruction_algorithms")

SIDES = ("img", "txt")


class StopMonitor:
    """One optimiser. `update` takes one observation per step (its own step count) and returns
    (converged_now, plateau_now); both are pure functions of the observations, nothing touches tensors or RNG."""

    def __init__(self, theta, patience, window, delta, keep_trace=False):
        self.theta, self.patience, self.window, self.delta = float(theta), int(patience), int(window), float(delta)
        self.steps = 0                  # steps observed = steps this optimiser ran
        self.segment = 0                # GAN image side: the generator layer; 0 otherwise
        self.conv_step = None           # own step index at which C_m >= theta held for the P-th consecutive time
        self.conv_segment = None
        self.plateaus = []              # [step, segment, action] for every plateau seen
        self.stop_step = None           # own step index of the last step run before stopping
        self.stop_reason = None         # 'plateau' | 'budget'
        self.trace = [] if keep_trace else None
        self._run = 0
        self._best = math.inf
        self._hist = deque(maxlen=self.window + 1)

    @property
    def stopped(self):
        return self.stop_reason is not None

    def new_segment(self, segment):
        """GAN image side: a new generator layer optimises a new variable, so the plateau window starts again."""
        self.segment = segment
        self._best = math.inf
        self._hist.clear()

    def update(self, match, conf):
        step = self.steps
        self.steps += 1
        if self.trace is not None:
            self.trace.append([step, self.segment, _r(match), _r(conf)])
        self._run = self._run + 1 if (conf is not None and conf >= self.theta) else 0
        converged_now = self.conv_step is None and self._run >= self.patience
        if converged_now:
            self.conv_step, self.conv_segment = step, self.segment
        if math.isfinite(match) and match < self._best:
            self._best = match
        self._hist.append(self._best)
        plateau_now = False
        if len(self._hist) == self.window + 1:
            old = self._hist[0]
            plateau_now = math.isfinite(old) and (old - self._best) < self.delta * abs(old)
        return converged_now, plateau_now

    def stop(self, reason):
        if not self.stopped:
            self.stop_step, self.stop_reason = self.steps - 1, reason

    def report(self):
        out = dict(steps_run=self.steps, conv_step=self.conv_step, conv_layer=self.conv_segment,
                   plateaus=self.plateaus, stop_step=self.stop_step, stop_reason=self.stop_reason)
        if self.trace is not None:
            out["trace_columns"] = ["step", "layer", "match_loss", "C_m"]
            out["trace"] = self.trace
        return out


def _r(v):
    return None if v is None else float(f"{v:.6g}")


class EarlyStopRun:
    """The monitors of one `reconstruct` call: mon[trial][side], plus the convergence snapshots snap[trial][side]."""

    def __init__(self, config, restarts):
        self.mode = config["early_stop"]
        self.stops = self.mode == "stop"
        c = config
        self.params = dict(theta_img=c["early_stop_conf_img"], theta_txt=c["early_stop_conf_txt"],
                           patience=c["early_stop_patience"], window=c["early_stop_window"],
                           delta=c["early_stop_delta"], img_plateau=bool(c.get("early_stop_img_plateau", False)),
                           gan_txt_plateau=bool(c.get("early_stop_gan_txt_plateau", False)))
        self.mon = [{s: StopMonitor(self.params[f"theta_{s}"], self.params["patience"], self.params["window"],
                                    self.params["delta"], keep_trace=self.mode == "trace") for s in SIDES}
                    for _ in range(restarts)]
        self.snap = [{s: None for s in SIDES} for _ in range(restarts)]
        self.image_done = [False] * restarts   # GAN path: the image search has ended for this restart
        logger.info(f"[B38] early_stop={self.mode} {self.params}")

    def stops_on(self, side, gan_image_moving=False):
        """Does a plateau stop this side (mode 'stop' only)? The image: only with early_stop_img_plateau. The text: yes,
        except on the GAN path while the image search still moves (then only with early_stop_gan_txt_plateau)."""
        if not self.stops:
            return False
        if side == "img":
            return self.params["img_plateau"]
        return not gan_image_moving or self.params["gan_txt_plateau"]

    def idle_action(self, side):
        """The logged action of a plateau that stops nothing."""
        if not self.stops:
            return "trace only"
        return "logged only (image runs its budget)" if side == "img" else "logged only (the image still moves)"

    def observe(self, rec, trial, side, snapshot, layer=None):
        """Feed the closure's last observation to mon[trial][side]; on convergence keep `snapshot()` (the
        reconstruction as it would be returned if the run ended now). Returns plateau_now."""
        match, c_img, c_txt = rec._es_obs
        m = self.mon[trial][side]
        converged_now, plateau_now = m.update(match, c_img if side == "img" else c_txt)
        where = f" (layer {layer})" if layer is not None else ""
        if converged_now:
            self.snap[trial][side] = snapshot()
            logger.info(f"[B38] restart {trial} {side}: converged at step {m.conv_step}{where}, "
                        f"C_{side} >= {m.theta} for {m.patience} steps")
        return plateau_now

    def note_plateau(self, trial, side, action, layer=None):
        m = self.mon[trial][side]
        if m.plateaus and m.plateaus[-1][1] == m.segment:   # the first plateau per segment ('trace' keeps going)
            return
        m.plateaus.append([m.steps - 1, m.segment, action])
        where = f" (layer {layer})" if layer is not None else ""
        logger.info(f"[B38] restart {trial} {side}: plateau at step {m.steps - 1}{where} "
                    f"(best matching loss improved < {m.delta:g} over {m.window} steps) -> {action}")

    def report(self):
        return dict(mode=self.mode, params=self.params,
                    restarts=[{s: self.mon[t][s].report() for s in SIDES} for t in range(len(self.mon))])

    def log_summary(self):
        for t, sides in enumerate(self.mon):
            for s, m in sides.items():
                logger.info(f"[B38] restart {t} {s}: steps run {m.steps}, converged at {m.conv_step}, "
                            f"plateaus {[p[0] for p in m.plateaus]}, stop {m.stop_reason} at {m.stop_step}")


def new_run(config, restarts):
    """An `EarlyStopRun`, or None for early_stop='none' (the loops then run exactly as before B38)."""
    mode = config.get("early_stop", "none")
    if mode not in EARLY_STOP_MODES:
        raise ValueError(f"early_stop={mode!r} is not one of {EARLY_STOP_MODES} (ledger B38)")
    if mode == "none":
        return None
    if not config.get("joint_shared_recon", True):
        raise ValueError("early_stop needs joint_shared_recon=true: with the legacy shared optimisers a stopped side "
                         "would still be moved by the other one (ledger B04/B05, B38)")
    return EarlyStopRun(config, restarts)


def converged_entry(rec, es, name, xs_img, xs_txt, img_indices, txt_indices):
    """The result entry [name, image, stats, text] at the convergence points: per side, among the restarts whose side
    converged, the snapshot with the lowest matching score (the choose_optimal rule); a side that never converged
    falls back to its final result over all restarts. None when no side of any restart converged."""
    if not any(es.snap[t][s] is not None for t in range(len(es.snap)) for s in SIDES):
        logger.info("[B38] no restart converged on either side: no convergence entry")
        return None
    n = len(es.snap)
    # per restart: each side's snapshot if that side converged, else its final result
    state = {"img": [es.snap[t]["img"] if es.snap[t]["img"] is not None else xs_img[t].detach() for t in range(n)],
             "txt": [es.snap[t]["txt"] if es.snap[t]["txt"] is not None else xs_txt[t].detach() for t in range(n)]}
    picked, score = {}, 0.0
    for side, indices in (("img", img_indices), ("txt", txt_indices)):
        conv = [t for t in range(n) if es.snap[t][side] is not None]
        trials = conv or list(range(n))
        scores = [float(rec._score_trial(state["img"][t], rec.input_data, state["txt"][t], indices=indices))
                  for t in trials]
        valid = [(sc, t) for sc, t in zip(scores, trials) if math.isfinite(sc)]
        best_score, best = min(valid) if valid else (math.inf, trials[0])
        picked[side] = state[side][best].clone()
        score += best_score
        logger.info(f"[B38] {name} {side}: restart {best} "
                    f"({'converged snapshot' if conv else 'no restart converged: final result'}), score {best_score:.4f}")
    return [name, picked["img"], {"opt": score}, picked["txt"]]

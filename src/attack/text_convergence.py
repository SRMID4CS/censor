"""B40 (Phase 2): the text convergence metrics (`length_iter`, `perf_iter`, ...; the MSGI text table, docs/main.tex
l.1013) of the joint attack loops (src/attack/joint.py).

Flat key `text_convergence`:
  reported  (default) one record per restart, checked after EVERY text step on both joint paths (GAN-free and GAN /
            GIFD); the run loop gets the record of the restart whose text is reported (the last result entry).
  legacy    (golden pin) the pre-fix record: GAN-free path only, one record shared by all restarts (the first restart
            to get there sets it, whichever restart is reported), checked every 50 iterations.

Per image: `length_iter` = first text step at which the de-embedded caption's [CLS]..[SEP] span had the true length
(`length_infered` True, `inferred_length`); `perf_iter` = first text step at which the caption equalled the ground truth
between [CLS] and [SEP] (`perfect_match` True); -1 = never; `true_length` = the ground truth's [CLS]..[SEP] span.
Ground truth is read only for these evaluation metrics; nothing feeds back into the attack (the oracle stop
`stop_at_text_perf_match` is off in every config).
"""
from __future__ import annotations

import copy
import logging

from utils.text_utils import get_true_length, infer_label_length_convergence, infer_label_perfect_match

logger = logging.getLogger("inversefed.reconstruction_algorithms")

from src.attack.constants import TEXT_CONVERGENCE_MODES


class TextConvergence:
    """records[trial][image]: the legacy dict keys, one dict per restart and image."""

    def __init__(self, restarts, gt_token_ids, tokenizer, bert_embedding):
        self.gt, self.tokenizer, self.bert_embedding = gt_token_ids, tokenizer, bert_embedding
        self.num_images = gt_token_ids.shape[0]
        true_len = [get_true_length(gt_token_ids[n].unsqueeze(0), tokenizer=tokenizer) for n in range(self.num_images)]
        self.records = [[dict(length_infered=False, perfect_match=False, length_iter=-1, perf_iter=-1, inferred_length=-1,
                              true_length=true_len[n]) for n in range(self.num_images)] for _ in range(restarts)]

    def observe(self, trial, step, captions):
        """After text step `step` of restart `trial`; captions = its text embeddings [num_images, seq, dim]."""
        for n, rec in enumerate(self.records[trial]):
            if rec["length_infered"] and rec["perfect_match"]:
                continue
            cap = captions[n].detach()
            if not rec["length_infered"]:
                inferred, correct = infer_label_length_convergence(cap, bert_embedding=self.bert_embedding,
                                                                   tokenizer=self.tokenizer, true_length=rec["true_length"])
                if inferred > 0:   # as legacy: the step and length of the latest inference until one is correct
                    rec["length_infered"], rec["length_iter"], rec["inferred_length"] = correct, step, inferred
                    if correct:
                        logger.info(f"[B40] restart {trial} image {n}: length inferred at text step {step}")
            if not rec["perfect_match"] and infer_label_perfect_match(cap, bert_embedding=self.bert_embedding,
                                                                      tokenizer=self.tokenizer,
                                                                      ground_truth_text_token_ids=self.gt[n]):
                rec["perfect_match"], rec["perf_iter"] = True, step
                logger.info(f"[B40] restart {trial} image {n}: perfect match at text step {step}")

    def all_perfect(self):
        """Some restart matches every image exactly (the oracle stop `stop_at_text_perf_match`)."""
        return any(all(r["perfect_match"] for r in recs) for recs in self.records)

    def reported(self, trial):
        logger.info(f"[B40] text convergence of the reported restart {trial}: {self.records[trial]}")
        return copy.deepcopy(self.records[trial])


def new_tracker(config, restarts, data_holder):
    """A `TextConvergence` for text attacks in mode 'reported', else None."""
    mode = config.get("text_convergence", "legacy")
    if mode not in TEXT_CONVERGENCE_MODES:
        raise ValueError(f"text_convergence={mode!r} is not one of {TEXT_CONVERGENCE_MODES} (ledger B40)")
    if mode == "legacy" or config["model"] not in ("FedCola_IMG_TXT", "FedCola_TXT") \
            or config.get("init_text") == "ground_truth" or data_holder.get("ground_truth_text") is None:
        return None
    return TextConvergence(restarts, data_holder.get("ground_truth_text"), data_holder.get("bert_tokenizer"),
                           data_holder.get("bert_embedding"))

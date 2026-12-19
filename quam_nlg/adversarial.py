"""QUAM penalty optimisation with LoRA adversarial models (follows ml-jku/quam, source/methods/quam.py).

For a question with K candidate answers (each candidate = one class) the answer-level
distribution is  p_theta(k) = softmax_k( s_k(theta) ), s_k = token log-likelihood of candidate k
given the few-shot prompt. The reference model theta_0 is the frozen base model (adapter off).

For every candidate j one adversarial model is optimised (as in the official code, where the
adversarial loss is the cross-entropy of the test point towards class j and the penalty is
added to the *training-set* loss):

    per step t:   minimise   obj_j(theta) + c_t * ( L_cal(theta; batch_t) - L_cal(theta_0; batch_t) )
    obj_j = -log p_theta(j),     c_t = c0 * eta ** (t // update_every)   ("exp")  or  c0 + eta*(t // update_every) ("lin")

L_cal is the mean token NLL on a calibration batch (the gold few-shot QA pairs play the role of the
training set). The trajectory is stored: Q[t, j, :] is the answer distribution of adversarial model j
after t steps (t = 0 is the reference), together with the calibration loss and objective values so that
the trajectory-combination rules of the official evaluation code (last / best / softmax / all) can be
applied afterwards.

Differences to the official code (deliberate, documented in the thesis): LoRA adapters instead of full
fine-tuning, one calibration mini-batch (not a full pass over the training data) per optimisation step,
and the candidates' sequence log-likelihoods as logits. penalty="quam_hinge" (penalise only loss increases; the linear official form rewards lowering the calibration loss below the reference) and penalty="kl" are *ablations* (token-level
KL to the reference on the calibration batch instead of the loss difference), not part of QUAM.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from .lm import Scorer
from .prompts import answer_suffix, calibration_pairs


@dataclass
class AdvConfig:
    steps: int = 25
    lr: float = 2e-3
    c0: float = 1.0               # initial penalty weight
    eta: float = 1.15             # schedule parameter ("exp": multiplicative, "lin": additive)
    c_schedule: str = "exp"       # "exp" | "lin"
    update_c_every: int = 1
    penalty: str = "quam"         # "quam" (official, linear) | "quam_abs" (penalise any change of the loss, c*|delta|), "quam_hinge" (only penalise loss increases) | "kl" (ablation)
    score: str = "sum"            # "sum" | "mean" token log-likelihood
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: object = "all-linear"
    n_shots: int = 4
    n_cal: int = 4                # calibration ("training") set = the few-shot examples of the prompt
    cal_batch: int = 2            # calibration pairs per optimisation step
    seed: int = 0

    def to_dict(self):
        return asdict(self)

    def c_at(self, step: int) -> float:
        k = step // self.update_c_every
        if self.c_schedule == "exp":
            return self.c0 * self.eta ** k
        if self.c_schedule == "lin":
            return self.c0 + self.eta * k
        raise ValueError(f"Unknown c_schedule {self.c_schedule!r}")


def build_lora_model(model, cfg: AdvConfig):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg.seed)
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.target_modules, bias="none")
    peft_model = get_peft_model(model, lcfg)
    peft_model.eval()  # no dropout noise (official code also avoids it for non-batchnorm nets)
    return peft_model


class AdversarialSearch:
    def __init__(self, peft_model, scorer: Scorer, cfg: AdvConfig):
        self.model, self.scorer, self.cfg = peft_model, scorer, cfg
        self.params = [p for p in peft_model.parameters() if p.requires_grad]
        if not self.params:
            raise RuntimeError("No trainable (LoRA) parameters found")
        self._init_state = [p.detach().clone() for p in self.params]
        cal = calibration_pairs(cfg.n_shots, cfg.n_cal)
        bs = max(1, cfg.cal_batch)
        self.cal_batches = [cal[i:i + bs] for i in range(0, len(cal), bs)]
        # Reference calibration statistics per batch (adapter disabled == theta_0).
        self.ref_logp, self.ref_nll = [], []
        with self.model.disable_adapter():
            for b in self.cal_batches:
                entries = scorer.answer_logprobs(b, grad=False)
                self.ref_logp.append([e[0] for e in entries])
                self.ref_nll.append(self._nll(entries))

    @staticmethod
    def _nll(entries) -> torch.Tensor:
        return torch.stack([-Scorer.token_logprobs(e).mean() for e in entries]).mean()

    def _kl_to_ref(self, entries, b: int) -> torch.Tensor:
        kls = [(r.exp() * (r - lp)).sum(-1).mean() for r, (lp, _) in zip(self.ref_logp[b], entries)]
        return torch.stack(kls).mean()

    def _reset(self):
        with torch.no_grad():
            for p, p0 in zip(self.params, self._init_state):
                p.copy_(p0)

    def _forward(self, cand_pairs, step: int, grad: bool):
        """Joint forward over the candidates and calibration batch (step mod n_batches)."""
        b = step % len(self.cal_batches)
        entries = self.scorer.answer_logprobs(cand_pairs + self.cal_batches[b], grad=grad)
        n = len(cand_pairs)
        toks = [Scorer.token_logprobs(e) for e in entries[:n]]
        s = torch.stack([t.sum() if self.cfg.score == "sum" else t.mean() for t in toks])
        cal = entries[n:]
        return s, self._nll(cal), self._kl_to_ref(cal, b), b

    def reference(self, prompt: str, answers: list[str]) -> torch.Tensor:
        pairs = [(prompt, answer_suffix(a)) for a in answers]
        with self.model.disable_adapter():
            s = self.scorer.sequence_scores(pairs, grad=False, mode=self.cfg.score)
        return F.softmax(s, dim=-1)

    def run(self, prompt: str, answers: list[str]) -> dict:
        cfg = self.cfg
        K, T = len(answers), cfg.steps
        pairs = [(prompt, answer_suffix(a)) for a in answers]
        p0 = self.reference(prompt, answers).cpu()
        ref_mean = float(torch.stack(self.ref_nll).mean())
        Q = torch.zeros(T + 1, K, K)
        cal_loss = torch.zeros(T + 1, K)     # absolute calibration-batch loss (official "train_loss")
        cal_delta = torch.zeros(T + 1, K)    # minus the reference loss on the same batch
        cal_kl = torch.zeros(T + 1, K)
        obj = torch.zeros(T + 1, K)
        Q[0] = p0
        obj[0] = -p0.log()
        cal_loss[0] = ref_mean
        for j in range(K):
            self._reset()
            opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)
            for t in range(T):
                s, nll, kl, b = self._forward(pairs, t, grad=True)
                logp = F.log_softmax(s, dim=-1)
                o = -logp[j]
                delta = nll - self.ref_nll[b]
                pen = {"quam": delta, "quam_hinge": F.relu(delta), "quam_abs": delta.abs(), "kl": kl}[cfg.penalty]
                loss = o + cfg.c_at(t) * pen
                if t > 0:
                    Q[t, j] = logp.exp().detach().cpu()
                    obj[t, j] = o.detach().cpu()
                    cal_loss[t, j] = nll.detach().cpu()
                    cal_delta[t, j] = delta.detach().cpu()
                    cal_kl[t, j] = kl.detach().cpu()
                else:
                    Q[t, j] = p0
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                s, nll, kl, b = self._forward(pairs, T, grad=False)
            logp = F.log_softmax(s, dim=-1)
            Q[T, j] = logp.exp().cpu()
            obj[T, j] = -logp[j].cpu()
            cal_loss[T, j] = nll.cpu()
            cal_delta[T, j] = (nll - self.ref_nll[b]).cpu()
            cal_kl[T, j] = kl.cpu()
        self._reset()
        return {"p0": p0, "Q": Q, "cal_loss": cal_loss, "cal_delta": cal_delta, "cal_kl": cal_kl,
                "obj": obj, "ref_cal_loss": ref_mean}

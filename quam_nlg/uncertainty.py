"""Answer-level uncertainty measures.

Setting A / B follow the formulas of the official QUAM evaluation code as used in the
practical work (helper_functions.py): 
  Setting B: aleatoric = H(p0);  total = -sum_c p0_c log q_c averaged over adversarial
             samples; epistemic = total - aleatoric (= expected KL(p0 || q)).
  Setting A: total = H(mean q); aleatoric = mean H(q); epistemic = total - aleatoric.
Here q are the answer-level distributions of the adversarial LoRA models and the
average runs over trajectory positions and models with weights w[P, M].
"""
from __future__ import annotations

import numpy as np

GAMMA = 1e-10
CLIP = 1e-14


def entropy(p, axis=-1):
    p = np.asarray(p, dtype=np.float64)
    return -(p * np.log(p + GAMMA)).sum(axis=axis)


def trajectory_weights(mode: str, cal_loss, cal_delta, obj, temperature: float = 1e-3,
                       slack: float = 1e-2, num_samples: int | None = None) -> np.ndarray:
    """Weights w[P, M] (sum to 1) over trajectory positions P (0 = reference) and adversarial models M.

    Mirrors the combination rules of the official QUAM evaluation code:
    last          final position only
    best          per model, the position with the lowest objective among those whose calibration loss
                  has not risen more than `slack` above the reference (position 0 is always allowed)
    softmax_loss  softmax(-cal_loss / temperature) over all positions 1.. and models; `num_samples`
                  restricts to the first positions (the official default uses n_models positions)
    uniform       all positions 1..
    """
    cal_loss, cal_delta, obj = (np.asarray(x, float) for x in (cal_loss, cal_delta, obj))
    P, M = cal_loss.shape
    w = np.zeros((P, M))
    if mode == "last":
        w[-1] = 1.0
    elif mode == "uniform":
        w[1:] = 1.0
    elif mode == "best":
        for j in range(M):
            ok = cal_delta[:, j] <= slack
            ok[0] = True
            cand = np.where(ok, obj[:, j], np.inf)
            w[int(cand.argmin()), j] = 1.0
    elif mode == "softmax_loss":
        hi = P if num_samples is None else min(P, 1 + num_samples)
        z = -cal_loss[1:hi] / temperature
        z = z - z.max()
        w[1:hi] = np.exp(z)
    else:
        raise ValueError(f"Unknown weighting mode {mode!r}")
    return w / w.sum()


def setting_b(p0, Q, w) -> dict:
    p0, Q, w = (np.asarray(x, dtype=np.float64) for x in (p0, Q, w))
    total = -(w * (p0[None, None, :] * np.log(Q + GAMMA)).sum(-1)).sum()
    aleatoric = -(((p0 + GAMMA) * np.log(p0 + GAMMA)).sum())
    return {"total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}


def setting_a(Q, w) -> dict:
    Q, w = np.asarray(Q, dtype=np.float64), np.asarray(w, dtype=np.float64)
    qbar = (w[..., None] * Q).sum((0, 1))
    total = entropy(qbar)
    aleatoric = (w * entropy(Q)).sum()
    return {"total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}


def baseline_scores(p0) -> dict:
    p0 = np.asarray(p0, dtype=np.float64)
    return {"maxprob_unc": 1.0 - p0.max(), "entropy_p0": entropy(p0)}


def all_scores(p0, Q, cal_loss, cal_delta, obj, mode: str, temperature: float = 1e-3, slack: float = 1e-2,
               num_samples: int | None = None, clip: float | None = CLIP) -> dict:
    w = trajectory_weights(mode, cal_loss, cal_delta, obj, temperature, slack, num_samples)
    b, a = setting_b(p0, Q, w), setting_a(Q, w)
    out = {f"B_{k}": v for k, v in b.items()}
    out.update({f"A_{k}": v for k, v in a.items()})
    out.update(baseline_scores(p0))
    if clip is not None:  # same convention as the practical work: clip before log plots / correlations
        for k in ("B_aleatoric", "B_epistemic", "A_aleatoric", "A_epistemic"):
            out[k] = max(out[k], clip)
    return out

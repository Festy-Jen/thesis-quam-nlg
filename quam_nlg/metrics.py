"""Evaluation of uncertainty scores: AUROC / AUPR / FPR@95TPR, bootstrap CIs, correlations."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve


def fpr_at_tpr(y, score, x: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    return float(fpr[np.abs(tpr - x).argmin()])


def evaluate_score(y, score) -> dict:
    """y=1 marks the event to detect (wrong answer / ambiguous question). NaN if only one class."""
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return {"AUROC": float("nan"), "AUPR": float("nan"), "FPR95": float("nan")}
    precision, recall, _ = precision_recall_curve(y, score)
    return {"AUROC": float(roc_auc_score(y, score)), "AUPR": float(auc(recall, precision)),
            "FPR95": fpr_at_tpr(y, score)}


def bootstrap_auroc(y, score, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], score[idx]))
    if len(vals) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def correlation(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"pearson": float("nan"), "spearman": float("nan")}
    return {"pearson": float(pearsonr(x, y)[0]), "spearman": float(spearmanr(x, y)[0])}


def paired_bootstrap_auroc_diff(y, score, baseline, n: int = 2000, seed: int = 0) -> dict:
    """AUROC(score) - AUROC(baseline) with a paired bootstrap over questions: 95% CI and a two-sided
    bootstrap p-value for 'difference = 0' (resample questions, keep both scores together)."""
    y, s, b = (np.asarray(x) for x in (y, score, baseline))
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            diffs.append(roc_auc_score(y[idx], s[idx]) - roc_auc_score(y[idx], b[idx]))
    diffs = np.asarray(diffs)
    obs = roc_auc_score(y, s) - roc_auc_score(y, b)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(obs), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "p": float(min(p, 1.0))}

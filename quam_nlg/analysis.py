"""Turn stored trajectories into uncertainty scores, metrics tables and plots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bootstrap_auroc, correlation, evaluate_score, paired_bootstrap_auroc_diff
from .uncertainty import all_scores, entropy

SCORE_COLS = ["K", "maxprob_unc", "entropy_p0", "A_aleatoric", "A_epistemic", "A_total",
              "B_aleatoric", "B_epistemic", "B_total"]


def load_records(path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    seen, out = set(), []
    for r in rows:  # keep the first record per question (duplicates arise if two processes wrote to one file)
        if r["uid"] in seen:
            continue
        seen.add(r["uid"]); out.append(r)
    if len(out) < len(rows):
        print(f"[load_records] {Path(path).name}: dropped {len(rows) - len(out)} duplicate records, kept {len(out)}")
    return out


def score_table(records, mode="last", temperature=1e-3, slack=1e-2, num_samples=None) -> pd.DataFrame:
    rows = []
    for r in records:
        s = all_scores(r["p0"], r["Q"], r["cal_loss"], r["cal_delta"], r["obj"], mode, temperature, slack, num_samples)
        p0 = np.asarray(r["p0"])
        top = int(p0.argmax())
        row = {"uid": r["uid"], "K": len(p0), "n_valid": r["n_valid"],
               "wrong": int(not r["valid"][top]), "ambiguous": int(r["n_valid"] >= 2),
               "greedy_wrong": int(not any(v and g for v, g in zip(r["valid"], r["is_greedy"]))), **s}
        tp = r.get("target_probs")
        if tp and np.sum(tp) > 0:
            tgt = np.asarray(tp, float) / np.sum(tp)
            q = p0[: len(tgt)] / max(p0[: len(tgt)].sum(), 1e-12)   # model distribution restricted to dataset answers
            row["target_entropy"] = float(entropy(tgt))
            row["target_kl"] = float((tgt * (np.log(tgt + 1e-12) - np.log(q + 1e-12))).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_table(df: pd.DataFrame, target: str, cols=SCORE_COLS, ci=True) -> pd.DataFrame:
    out = []
    for c in cols:
        m = evaluate_score(df[target], df[c])
        if ci:
            m["AUROC_lo"], m["AUROC_hi"] = bootstrap_auroc(df[target], df[c])
            if c not in ("maxprob_unc", "K"):
                d = paired_bootstrap_auroc_diff(df[target], df[c], df["maxprob_unc"])
                m["dAUROC_vs_maxprob"], m["d_lo"], m["d_hi"], m["d_p"] = d["diff"], d["lo"], d["hi"], d["p"]
        out.append({"score": c, **m})
    return pd.DataFrame(out)


def disentanglement_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in ("A", "B"):
        rows.append({"setting": s, **correlation(df[f"{s}_aleatoric"], df[f"{s}_epistemic"])})
    return pd.DataFrame(rows)


def weighting_sensitivity(records, modes=(("last", 1e-3), ("best", 1e-3), ("uniform", 1e-3),
                                          ("softmax_loss", 1e-3), ("softmax_loss", 1e-1), ("softmax_loss", 1.0))) -> pd.DataFrame:
    rows = []
    for mode, temp in modes:
        df = score_table(records, mode, temp)
        rows.append({"mode": mode, "temperature": temp if mode == "softmax_loss" else np.nan,
                     "mean_B_epistemic": df["B_epistemic"].mean(), "median_B_epistemic": df["B_epistemic"].median(),
                     "AUROC_wrong_B_epi": evaluate_score(df["wrong"], df["B_epistemic"])["AUROC"],
                     "AUROC_wrong_maxprob": evaluate_score(df["wrong"], df["maxprob_unc"])["AUROC"]})
    return pd.DataFrame(rows)


def make_plots(df: pd.DataFrame, out_dir, tag="") -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in ("A", "B"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        ax = axes[0]
        for val, marker, color in ((0, "o", "tab:blue"), (1, "^", "tab:red")):
            sub = df[df["wrong"] == val]
            ax.scatter(sub[f"{s}_aleatoric"], sub[f"{s}_epistemic"], marker=marker, c=color, alpha=0.7,
                       label=f"model answer wrong: {'yes' if val else 'no'} (n={len(sub)})")
        ax.legend(fontsize=8); ax.set_title(f"Setting {s}: coloured by correctness")
        ax = axes[1]
        if "target_entropy" in df and df["target_entropy"].notna().any():
            sub = df.dropna(subset=["target_entropy"])
            sc = ax.scatter(sub[f"{s}_aleatoric"], sub[f"{s}_epistemic"], c=sub["target_entropy"], cmap="viridis")
            fig.colorbar(sc, ax=ax, label="entropy of dataset target distribution")
        ax.set_title(f"Setting {s}: coloured by true ambiguity")
        for ax in axes:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Aleatoric"); ax.set_ylabel("Epistemic")
        fig.tight_layout(); p = out_dir / f"alea_vs_epi_setting_{s}{tag}.png"; fig.savefig(p, dpi=200); plt.close(fig)
        paths.append(p)
    corr = df[SCORE_COLS].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(SCORE_COLS)), SCORE_COLS, rotation=60, ha="right"); ax.set_yticks(range(len(SCORE_COLS)), SCORE_COLS)
    for i in range(len(SCORE_COLS)):
        for j in range(len(SCORE_COLS)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Spearman correlations"); fig.tight_layout()
    p = out_dir / f"spearman_matrix{tag}.png"; fig.savefig(p, dpi=200); plt.close(fig); paths.append(p)
    return paths


def target_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Does each score track the entropy of the dataset's target answer distribution (true ambiguity)?"""
    if "target_entropy" not in df or df["target_entropy"].notna().sum() < 3:
        return pd.DataFrame()
    sub = df.dropna(subset=["target_entropy"])
    rows = [{"score": c, **correlation(sub["target_entropy"], sub[c])} for c in SCORE_COLS]
    return pd.DataFrame(rows)


def adversary_diagnostics(records) -> pd.DataFrame:
    """Did the penalty hold the adversaries near the reference, or did they collapse to one-hot answers?
    Collapse makes epistemic scores degenerate (A_epistemic -> ln K, B_epistemic -> saturated)."""
    rows = []
    for r in records:
        Q, p0 = np.asarray(r["Q"]), np.asarray(r["p0"])
        K = len(p0)
        final = Q[-1]                                   # [models, classes]
        achieved = np.diag(final)                       # confidence reached in the targeted candidate
        rows.append({"uid": r["uid"], "K": K, "maxprob_ref": p0.max(),
                     "achieved_conf_mean": achieved.mean(), "collapsed_frac": float((final.max(1) > 0.99).mean()),
                     "cal_delta_last": float(np.mean(np.asarray(r["cal_delta"])[-1])),
                     "cal_kl_last": float(np.mean(np.asarray(r["cal_kl"])[-1])), "lnK": float(np.log(K)),
                     "A_total_last": float(entropy(final.mean(0)))})
    return pd.DataFrame(rows)


def trajectory_plot(records, path) -> Path:
    """Mean (+-1 std over questions x adversaries) trajectories: confidence reached in the targeted candidate,
    calibration-loss change and calibration KL. Shows whether adversaries drift gradually (a usable trajectory)
    or jump to one-hot within a step or two (the constraint never binds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conf, dl, kl = [], [], []
    for r in records:
        Q = np.asarray(r["Q"])
        conf.append(np.stack([Q[:, j, j] for j in range(Q.shape[1])], axis=1))
        dl.append(np.asarray(r["cal_delta"])); kl.append(np.asarray(r["cal_kl"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, series, title in zip(axes, (conf, dl, kl), ("confidence in targeted candidate", "calibration loss - reference", "calibration KL to reference")):
        x = np.concatenate(series, axis=1)           # [positions, questions*models]
        m, s = x.mean(1), x.std(1)
        ax.plot(m); ax.fill_between(range(len(m)), m - s, m + s, alpha=0.25)
        ax.set_xlabel("optimisation step"); ax.set_title(title)
    fig.tight_layout(); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200); plt.close(fig)
    return path

"""Create the thesis tables (LaTeX, booktabs) and figures from one or more result files.

Usage: python scripts/make_report_assets.py --run main=results/main_k4.jsonl --run kl=results/kl_k4.jsonl \
           --baseline main --out report_assets
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from quam_nlg import analysis as A

NAMES = {"maxprob_unc": "Max-probability", "entropy_p0": "Entropy of $p_0$", "A_aleatoric": "Setting A aleatoric",
         "A_epistemic": "Setting A epistemic", "A_total": "Setting A total", "B_epistemic": "Setting B epistemic",
         "B_total": "Setting B total", "K": "Number of candidates"}


def esc(s: str) -> str:
    """Escape underscores outside math mode only."""
    parts = s.split("$")
    return "$".join(x.replace("_", "\\_") if i % 2 == 0 else x for i, x in enumerate(parts))


def tex_table(df: pd.DataFrame, caption: str, label: str, fmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["\\begin{table}[t]\n\\centering\n\\small", "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}\\toprule",
             esc(" & ".join(cols)) + " \\\\\\midrule"]
    for _, r in df.iterrows():
        cells = [str(r[c]) if isinstance(r[c], str) else ("--" if pd.isna(r[c]) else fmt.format(r[c])) for c in cols]
        lines.append(esc(" & ".join(cells)) + " \\\\")
    lines.append("\\bottomrule\\end{tabular}\n" + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=path.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("report_assets"))
    ap.add_argument("--mode", default="last")
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.run:
        n, p = spec.split("=", 1)
        runs[n] = A.load_records(p)
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    cols = ["maxprob_unc", "entropy_p0", "A_aleatoric", "A_epistemic", "A_total", "B_epistemic", "B_total"]
    diag_rows, auroc_rows, corr_rows = [], [], []
    for name, R in runs.items():
        df = A.score_table(R, a.mode)
        df.to_csv(a.out / f"scores_{name}.csv", index=False)
        t = A.metrics_table(df, "wrong", cols=cols)
        t["score"] = t["score"].map(NAMES)
        keep = t[["score", "AUROC", "AUROC_lo", "AUROC_hi", "dAUROC_vs_maxprob", "d_p"]].rename(
            columns={"score": "Score", "AUROC_lo": "CI low", "AUROC_hi": "CI high", "dAUROC_vs_maxprob": "$\\Delta$ vs max-prob", "d_p": "p"})
        (a.out / "tables" / f"detection_{name}.tex").write_text(tex_table(
            keep, f"Wrong-answer detection on {len(df)} questions ({int(df.wrong.sum())} wrong), run \\texttt{{{name}}}. "
                  "AUROC with 95\\% bootstrap interval; $\\Delta$ and $p$ from a paired bootstrap against max-probability.", f"tab:detection-{name}"))
        d = A.adversary_diagnostics(R).drop(columns="uid").mean()
        diag_rows.append({"Run": name, "n": len(df), "collapsed": d.collapsed_frac, "conf. reached": d.achieved_conf_mean,
                          "cal. loss change": d.cal_delta_last, "cal. KL": d.cal_kl_last})
        ta = A.target_agreement(df)
        for s in ("A", "B"):
            c = A.disentanglement_table(df).set_index("setting").loc[s]
            corr_rows.append({"Run": name, "Setting": s, "Spearman alea-epi": c.spearman})
        if len(ta):
            ta["score"] = ta["score"].map(lambda x: NAMES.get(x, x))
            (a.out / "tables" / f"target_{name}.tex").write_text(tex_table(
                ta[["score", "pearson", "spearman"]].rename(columns={"score": "Score"}),
                f"Correlation of each score with the entropy of the dataset's target answer distribution, run \\texttt{{{name}}}.", f"tab:target-{name}"))
        A.make_plots(df, a.out / "figures", tag=f"_{name}")
        A.trajectory_plot(R, a.out / "figures" / f"trajectories_{name}.png")
        w = A.weighting_sensitivity(R).rename(columns={"mean_B_epistemic": "mean B epi.", "AUROC_wrong_B_epi": "AUROC B epi.", "AUROC_wrong_maxprob": "AUROC max-prob"})
        (a.out / "tables" / f"weighting_{name}.tex").write_text(tex_table(
            w[["mode", "temperature", "mean B epi.", "AUROC B epi.", "AUROC max-prob"]].rename(columns={"mode": "Rule", "temperature": "$\\tau$"}),
            f"Sensitivity to the trajectory combination rule, run \\texttt{{{name}}}.", f"tab:weighting-{name}"))
        auroc_rows.append((name, t))
    (a.out / "tables" / "diagnostics.tex").write_text(tex_table(pd.DataFrame(diag_rows), "Adversary diagnostics: fraction of adversaries that collapsed to one-hot answers, mean confidence reached, and drift on the calibration set.", "tab:diagnostics"))
    (a.out / "tables" / "alea_epi_corr.tex").write_text(tex_table(pd.DataFrame(corr_rows), "Spearman correlation between aleatoric and epistemic scores.", "tab:alea-epi"))
    # AUROC bar chart across runs
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.8 / len(auroc_rows)
    for i, (name, t) in enumerate(auroc_rows):
        x = np.arange(len(t)) + i * w
        ax.bar(x, t.AUROC, w, yerr=[t.AUROC - t.AUROC_lo, t.AUROC_hi - t.AUROC], capsize=2, label=name)
    ax.axhline(0.5, color="k", lw=0.8, ls="--"); ax.set_xticks(np.arange(len(auroc_rows[0][1])) + 0.4 - w / 2, [s.replace("Setting ", "") for s in auroc_rows[0][1].score], rotation=40, ha="right")
    ax.set_ylabel("AUROC (wrong answer)"); ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.18), frameon=False, labels=["absolute","KL","no penalty","linear"]) if False else ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.15), frameon=False); fig.tight_layout(); fig.savefig(a.out / "figures" / "auroc_comparison.png", dpi=200)
    print("written to", a.out, sorted(p.name for p in (a.out / "tables").iterdir()))


if __name__ == "__main__":
    main()

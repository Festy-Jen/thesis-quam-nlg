"""Analyse the known-truth control (data/known_truth.jsonl run through scripts/run_experiment.py).

Question: do the scores separate groups whose type of uncertainty is known by construction?
  unknown   vs known      -> epistemic scores should be higher (an invented entity cannot be known)
  ambiguous vs known      -> aleatoric scores should be higher (three equally valid answers)
  ambiguous vs unknown    -> the pattern should differ between the two kinds of uncertainty
Reports AUROC with 95% bootstrap intervals, group means and a sign test over the matched known/unknown pairs."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from quam_nlg import analysis as A
from quam_nlg.metrics import bootstrap_auroc, evaluate_score

SCORES = ["maxprob_unc", "entropy_p0", "A_aleatoric", "A_epistemic", "A_total", "B_epistemic", "B_total"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, nargs="+", help="one or more .jsonl files (e.g. the two GPU halves)")
    ap.add_argument("--mode", default="last")
    a = ap.parse_args(argv)
    recs = []
    for f in a.results:
        recs += A.load_records(f)
    df = A.score_table(recs, a.mode)
    df["group"] = df.uid.str.extract(r"kt_([a-z]+)_")[0]
    df["pair"] = df.uid.str.extract(r"_(\d+)$")[0]
    print("questions per group:", df.group.value_counts().to_dict())
    print("\n== group means ==\n", df.groupby("group")[["K"] + SCORES].mean().round(3).to_string())
    greedy_ok = df.assign(g=1 - df.greedy_wrong).groupby("group").g.mean().round(2).to_dict()
    print("share of questions whose greedy answer matches a listed answer:", greedy_ok)

    def task(pos, neg, title):
        d = df[df.group.isin([pos, neg])]
        y = (d.group == pos).astype(int)
        rows = []
        for s in SCORES:
            m = evaluate_score(y, d[s]); lo, hi = bootstrap_auroc(y, d[s], n=2000)
            rows.append({"score": s, "AUROC": round(m["AUROC"], 3), "lo": round(lo, 3), "hi": round(hi, 3)})
        print(f"\n== {title}: {pos} (n={int(y.sum())}) vs {neg} (n={int((1 - y).sum())}) ==\n", pd.DataFrame(rows).to_string(index=False))

    task("unknown", "known", "epistemic test (expect high AUROC for epistemic scores)")
    task("ambiguous", "known", "aleatoric test (expect high AUROC for aleatoric scores)")
    task("unknown", "ambiguous", "unknown vs ambiguous")

    k = df[df.group == "known"].set_index("pair"); u = df[df.group == "unknown"].set_index("pair")
    common = k.index.intersection(u.index)
    print(f"\n== matched pairs (same template, real vs invented entity), n={len(common)} ==")
    for s in ("B_epistemic", "A_epistemic", "entropy_p0", "maxprob_unc"):
        diff = (u.loc[common, s] - k.loc[common, s]).to_numpy()
        npos = int((diff > 0).sum()); n = int((diff != 0).sum())
        p = binomtest(npos, n).pvalue if n else float("nan")
        print(f"{s:12s} unknown > known in {npos}/{n} pairs, mean difference {diff.mean():+.3f}, sign test p={p:.3f}")


if __name__ == "__main__":
    main()

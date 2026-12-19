"""Compute metrics tables and plots from a results .jsonl file."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quam_nlg import analysis as A


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--mode", default="last", choices=("last", "best", "uniform", "softmax_loss"))
    ap.add_argument("--temperature", type=float, default=1e-3)
    ap.add_argument("--out-dir", type=Path, default=Path("results/analysis"))
    a = ap.parse_args(argv)
    recs = A.load_records(a.results)
    df = A.score_table(recs, a.mode, a.temperature)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.results.stem
    df.to_csv(a.out_dir / f"{stem}_scores.csv", index=False)
    # NOTE: every AmbigQA*/MAQA* question has >= 2 valid answers, so "ambiguous" has no negatives; skipped when degenerate.
    for target in ("wrong", "ambiguous"):
        if df[target].nunique() < 2:
            print(f"\n== detect {target}: skipped (only one class present) =="); continue
        t = A.metrics_table(df, target)
        t.to_csv(a.out_dir / f"{stem}_auroc_{target}.csv", index=False)
        print(f"\n== detect {target} (n={len(df)}, positives={int(df[target].sum())}) ==\n{t.round(3).to_string(index=False)}")
    print("\n== alea/epi correlation ==\n", A.disentanglement_table(df).round(3).to_string(index=False))
    diag = A.adversary_diagnostics(recs); diag.to_csv(a.out_dir / f"{stem}_adversary_diagnostics.csv", index=False)
    print("\n== adversary diagnostics (means) ==\n", diag.drop(columns="uid").mean().round(4).to_string())
    ta = A.target_agreement(df)
    if len(ta):
        ta.to_csv(a.out_dir / f"{stem}_target_agreement.csv", index=False)
        print("\n== correlation of each score with the entropy of the dataset target distribution ==\n", ta.round(3).to_string(index=False))
        print("mean KL(target || model restricted to dataset answers):", round(df["target_kl"].mean(), 4))
    w = A.weighting_sensitivity(recs); w.to_csv(a.out_dir / f"{stem}_weighting.csv", index=False)
    print("\n== trajectory weighting sensitivity ==\n", w.round(4).to_string(index=False))
    print("trajectory plot:", A.trajectory_plot(recs, a.out_dir / f"trajectories_{stem}.png"))
    print("plots:", [str(p) for p in A.make_plots(df, a.out_dir, tag=f"_{stem}")])


if __name__ == "__main__":
    main()

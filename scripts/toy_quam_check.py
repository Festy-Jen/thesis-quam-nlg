"""Positive control for the QUAM code path on a toy classifier with known uncertainty structure.

3-class 2-D problem: classes 0 and 1 are well separated, classes 1 and 2 overlap (irreducible = aleatoric
uncertainty), and far away from the data nothing is known (epistemic uncertainty). A small MLP is trained, then for
every test point one adversary per class is optimised with the absolute penalty on the training loss (the same
objective as in quam_nlg/adversarial.py), and the trajectories are scored with quam_nlg.uncertainty (the code used
for the language-model experiments).
Expected if the method and the scoring code work: B_epistemic / A_epistemic highest far from the data,
aleatoric (entropy of p0) highest in the overlap region."""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from quam_nlg.uncertainty import all_scores


def make_data(n, rng):
    centers = np.array([[-3.0, 0.0], [1.0, 0.0], [2.2, 0.0]])
    y = rng.integers(0, 3, n)
    x = centers[y] + rng.normal(0, 0.7, (n, 2))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y)


def train(x, y, seed, epochs=400):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(net(x), y).backward(); opt.step()
    return net


def adversaries(net, xs, x_tr, y_tr, c0, lr, steps):
    """Returns p0, Q[T+1, C, C], cal_loss, cal_delta, obj for one test point xs (shape [1, 2])."""
    C = 3
    with torch.no_grad():
        p0 = F.softmax(net(xs), -1)[0]
        ref = F.cross_entropy(net(x_tr), y_tr).item()
    Q = torch.zeros(steps + 1, C, C); cal = torch.zeros(steps + 1, C); obj = torch.zeros(steps + 1, C)
    Q[0] = p0; cal[0] = ref; obj[0] = -p0.log()
    for j in range(C):
        adv = copy.deepcopy(net)
        opt = torch.optim.Adam(adv.parameters(), lr)
        for t in range(1, steps + 1):
            opt.zero_grad()
            logp = F.log_softmax(adv(xs), -1)[0]
            tr = F.cross_entropy(adv(x_tr), y_tr)
            loss = -logp[j] + c0 * (tr - ref).abs()
            loss.backward(); opt.step()
            with torch.no_grad():
                lp = F.log_softmax(adv(xs), -1)[0]
                Q[t, j] = lp.exp(); obj[t, j] = -lp[j]; cal[t, j] = F.cross_entropy(adv(x_tr), y_tr)
    return p0.numpy(), Q.numpy(), cal.numpy(), (cal - ref).numpy(), obj.numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--c0", type=float, default=50.0); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--n-points", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    x_tr, y_tr = make_data(400, rng)
    net = train(x_tr, y_tr, a.seed)
    # test groups with known structure
    groups = {
        "core (class 0 centre)": np.array([[-3.0, 0.0]]) + rng.normal(0, 0.3, (a.n_points, 2)),
        "overlap (classes 1/2)": np.array([[1.6, 0.0]]) + rng.normal(0, 0.3, (a.n_points, 2)),
        "far from data": np.array([[0.0, 9.0]]) + rng.normal(0, 1.5, (a.n_points, 2)) * np.array([[3.0, 1.0]]),
    }
    rows = []
    for g, pts in groups.items():
        for p in pts:
            xs = torch.tensor(p[None], dtype=torch.float32)
            s = all_scores(*adversaries(net, xs, x_tr, y_tr, a.c0, a.lr, a.steps), mode="last")
            rows.append((g, s))
    keys = ["entropy_p0", "A_aleatoric", "A_epistemic", "B_epistemic"]
    print(f"settings: c0={a.c0}, lr={a.lr}, steps={a.steps}, {a.n_points} points per group, seed {a.seed}")
    print(f"{'group':26s}" + "".join(f"{k:>14s}" for k in keys))
    for g in groups:
        print(f"{g:26s}" + "".join(f"{np.mean([s[k] for gg, s in rows if gg == g]):14.4f}" for k in keys))

    def auc(pos, neg, key):
        y = [1] * sum(g == pos for g, _ in rows) + [0] * sum(g == neg for g, _ in rows)
        v = [s[key] for g, s in rows if g == pos] + [s[key] for g, s in rows if g == neg]
        return roc_auc_score(y, v)
    print("\nAUROC far-from-data vs core:      " + "  ".join(f"{k}={auc('far from data', 'core (class 0 centre)', k):.2f}" for k in keys))
    print("AUROC far-from-data vs overlap:   " + "  ".join(f"{k}={auc('far from data', 'overlap (classes 1/2)', k):.2f}" for k in keys))
    print("AUROC overlap vs core:            " + "  ".join(f"{k}={auc('overlap (classes 1/2)', 'core (class 0 centre)', k):.2f}" for k in keys))


if __name__ == "__main__":
    main()

import numpy as np, pytest, torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from quam_nlg.adversarial import AdvConfig, AdversarialSearch, build_lora_model
from quam_nlg.data import QAItem, parse_item, normalize_answer, answers_match
from quam_nlg.lm import Scorer
from quam_nlg.pipeline import build_candidates, run_questions, select_balanced
from quam_nlg import analysis as A
from quam_nlg.uncertainty import trajectory_weights, setting_a, setting_b, entropy


class CharTok:
    pad_token_id = 0; eos_token_id = 0
    def encode(self, text, add_special_tokens=False): return [1 + (ord(c) % 120) for c in text]
    def decode(self, ids, skip_special_tokens=True): return "".join(chr(32 + (int(i) % 90)) for i in ids)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048))
    model.eval()
    return model, Scorer(model, CharTok(), "cpu")


def test_scorer_is_normalised(setup):
    _, scorer = setup
    (logp, tgt), = scorer.answer_logprobs([("Question: hi\nAnswer:", " Paris\n")])
    assert logp.shape[0] == 7 and torch.allclose(logp.exp().sum(-1), torch.ones(7), atol=1e-4)


def test_adversarial_search(setup):
    model, scorer = setup
    cfg = AdvConfig(steps=8, lr=5e-3, c0=1.0, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
    peft_model = build_lora_model(model, cfg)
    search = AdversarialSearch(peft_model, scorer, cfg)
    res = search.run("Question: Capital?\nAnswer:", ["Paris", "Rome", "Berlin"])
    Q, p0 = res["Q"], res["p0"]
    assert Q.shape == (9, 3, 3) and torch.allclose(Q.sum(-1), torch.ones(9, 3), atol=1e-4)
    assert torch.allclose(Q[0], p0.expand(3, 3), atol=1e-6)
    low = [j for j in range(3) if p0[j] < 0.5]  # candidates with headroom (random model can be very peaked)
    assert low
    for j in low:  # confidence in the targeted candidate must go up
        assert Q[-1, j, j] > p0[j]
    assert (res["cal_kl"] >= -1e-6).all()
    assert res["cal_loss"].shape == (9, 3) and res["obj"].shape == (9, 3)
    assert abs(cfg.c_at(3) - 1.15 ** 3) < 1e-9
    # adapter reset: reference unchanged after the search
    assert torch.allclose(search.reference("Question: Capital?\nAnswer:", ["Paris", "Rome", "Berlin"]), p0, atol=1e-5)


def test_penalty_restrains_drift(setup):
    model, scorer = setup
    drift = {}
    for c0 in (0.0, 200.0):
        cfg = AdvConfig(steps=8, lr=5e-3, c0=c0, eta=1.0, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
        search = AdversarialSearch(build_lora_model(model, cfg), scorer, cfg)
        drift[c0] = search.run("Question: Capital?\nAnswer:", ["Paris", "Rome"])["cal_delta"][-1].mean().item()
    assert drift[200.0] <= drift[0.0] + 1e-9


def test_uncertainty_formulas_and_weights():
    rng = np.random.default_rng(0)
    Q = rng.dirichlet(np.ones(4), size=(6, 4)); p0 = rng.dirichlet(np.ones(4))
    cl, cd, ob = rng.random((6, 4)), rng.normal(0, 0.05, (6, 4)), rng.random((6, 4))
    for mode in ("last", "uniform", "best", "softmax_loss"):
        w = trajectory_weights(mode, cl, cd, ob)
        assert w.shape == (6, 4) and abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
    # 'best': per model exactly one position, feasible and with the lowest objective among feasible ones
    w = trajectory_weights("best", cl, cd, ob, slack=1e-2)
    for j in range(4):
        pos = np.flatnonzero(w[:, j])
        assert len(pos) == 1
        ok = cd[:, j] <= 1e-2; ok[0] = True
        assert pos[0] == np.where(ok, ob[:, j], np.inf).argmin()
    # a tiny temperature concentrates the softmax weights on the lowest-loss entry
    w = trajectory_weights("softmax_loss", cl, cd, ob, temperature=1e-6)
    assert w[1:].max() > 0.99
    w = trajectory_weights("uniform", cl, cd, ob)
    b = setting_b(p0, Q, w); qa = setting_a(Q, w)
    kl = (p0 * (np.log(p0) - np.log(Q))).sum(-1)
    np.testing.assert_allclose(b["epistemic"], (w * kl).sum(), atol=1e-6)
    assert qa["epistemic"] >= -1e-9  # Jensen
    assert abs(entropy(np.ones(4) / 4) - np.log(4)) < 1e-6


def test_data_helpers():
    assert normalize_answer("The Nile!") == "nile"
    it = parse_item({"rephrased_question": "q?", "answers": [["Paris"], "paris", "Rome"], "probs": [0.5, 0.2, 0.3]}, 0)
    assert it.answers == ["Paris", "Rome"] and abs(it.probs[0] - 0.7) < 1e-9
    ans, valid, g = build_candidates(it, "Berlin", samples=["Madrid", "rome", "Berlin"])
    assert ans == ["Paris", "Rome", "Berlin", "Madrid"] and valid == [True, True, False, False]
    assert g == [False, False, True, False]
    ans, valid, g = build_candidates(it, "rome")
    assert len(ans) == 2 and g == [False, True]
    ans, valid, g = build_candidates(it, "x", samples=["a", "b", "c", "d", "e", "f"], max_candidates=4)
    assert len(ans) == 4 and ans[2] == "x"  # greedy always kept, cap respected
    assert answers_match("Barack Obama", "Obama") and not answers_match("Paris", "Rome")
    assert len(select_balanced([True, False, True, False, True], 4)) == 4


def test_end_to_end_and_analysis(setup, tmp_path):
    model, scorer = setup
    items = [QAItem(str(i), f"Question number {i}?", ["Alpha", "Beta", "Gamma"][: 2 + i % 2], [0.3, 0.7, 0.0][: 2 + i % 2] if i % 2 == 0 else [0.2, 0.5, 0.3][: 2 + i % 2]) for i in range(6)]
    cfg = AdvConfig(steps=4, lr=5e-3, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
    peft_model = build_lora_model(model, cfg)
    out = tmp_path / "r.jsonl"
    run_questions(items, scorer, peft_model, cfg, out, log=lambda *_: None)
    run_questions(items, scorer, peft_model, cfg, out, log=lambda *_: None)  # resume: no duplicates
    recs = A.load_records(out)
    assert len(recs) == 6
    df = A.score_table(recs, "last")
    assert {"B_epistemic", "A_aleatoric", "maxprob_unc"} <= set(df.columns) and np.isfinite(df[A.SCORE_COLS].values).all()
    assert len(A.target_agreement(df)) == len(A.SCORE_COLS) and np.isfinite(df.target_kl).all()
    assert len(A.weighting_sensitivity(recs)) == 6
    assert df.n_valid.min() >= 1 and set(df.wrong) <= {0, 1}
    assert all(p.exists() for p in A.make_plots(df, tmp_path))
    assert A.trajectory_plot(recs, tmp_path / 'traj.png').exists()


def test_diagnostics_and_paired_bootstrap(setup, tmp_path):
    from quam_nlg.metrics import paired_bootstrap_auroc_diff
    model, scorer = setup
    items = [QAItem(str(i), f"Q number {i}?", ["Alpha", "Beta"]) for i in range(5)]
    cfg = AdvConfig(steps=3, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
    out = tmp_path / "d.jsonl"
    run_questions(items, scorer, build_lora_model(model, cfg), cfg, out, log=lambda *_: None)
    d = A.adversary_diagnostics(A.load_records(out))
    assert {"achieved_conf_mean", "collapsed_frac", "cal_delta_last"} <= set(d.columns) and len(d) == 5
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 60); s1 = y + rng.normal(0, 0.5, 60); s2 = rng.normal(size=60)
    r = paired_bootstrap_auroc_diff(y, s1, s2, n=300)
    assert r["diff"] > 0 and r["lo"] <= r["diff"] <= r["hi"] and 0 <= r["p"] <= 1


def test_hinge_penalty_runs(setup):
    model, scorer = setup
    for pen in ("quam", "quam_hinge", "quam_abs", "kl"):
        cfg = AdvConfig(steps=3, penalty=pen, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
        res = AdversarialSearch(build_lora_model(model, cfg), scorer, cfg).run("Question: Capital?\nAnswer:", ["Paris", "Rome"])
        assert torch.isfinite(res["Q"]).all()


def test_fixed_k_and_first_line(setup, tmp_path):
    from quam_nlg.lm import first_line
    assert first_line("\n  \nParis \nRome") == "Paris" and first_line("\n") == ""
    model, scorer = setup
    items = [QAItem(str(i), f"Question {i}?", [f"Ans{i}a", f"Ans{i}b"]) for i in range(6)]
    cfg = AdvConfig(steps=2, n_shots=2, n_cal=4, cal_batch=2, lora_r=4)
    out = tmp_path / "k.jsonl"
    run_questions(items, scorer, build_lora_model(model, cfg), cfg, out, n_samples=1, max_candidates=4, fixed_k=4, log=lambda *_: None)
    recs = A.load_records(out)
    assert recs and all(len(r["answers"]) == 4 for r in recs)


def test_custom_items_loader(tmp_path):
    from quam_nlg.data import load_custom_items
    f = tmp_path / "q.jsonl"
    f.write_text('{"uid": "a", "question": "Q1?", "answers": []}\n{"uid": "b", "question": "Q2?", "answers": ["x", "y"], "probs": [0.5, 0.5]}\n')
    items = load_custom_items(f)
    assert [i.uid for i in items] == ["a", "b"] and items[0].answers == [] and items[1].probs == [0.5, 0.5]

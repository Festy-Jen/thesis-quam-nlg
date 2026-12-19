# Penalty optimisation for uncertainty estimation in NLG (BSc thesis code)

QUAM-style uncertainty for answer-level predictions of a small LLM (default `Qwen/Qwen3.5-0.8B`)
on AmbigQA* / MAQA*.

## Method
1. Prompt = instruction + 4 few-shot QA pairs (fix the answer format) + the question.
2. Candidates = the dataset's answer variants (valid) + the model's greedy answer + 3 of its own temperature samples (+ optional distractors). Model answers that match no dataset answer (normalised, containment allowed) are *invalid*; this is where wrong answers come from. Each candidate is one class (max 6).
3. Answer-level distribution `p(k) = softmax_k(log-likelihood of candidate k)`. The reference `p0` comes from the frozen base model.
4. For each candidate j a fresh LoRA adapter is optimised as in the official QUAM code (`source/methods/quam.py`): minimise `-log p(j) + c_t * (L_cal(theta) - L_cal(theta_0))` with the schedule `c_t = c0 * eta^(t // update_every)`. `L_cal` is the NLL on a calibration batch (gold few-shot QA pairs act as the training set). The full trajectory is stored. `--penalty kl` is an ablation, not QUAM.
5. Uncertainty: Setting A / B exactly as in the practical work; trajectory combination as in the official evaluation code: `last | best | softmax_loss (temperature) | uniform`; baselines: max-probability and entropy of `p0`.
6. Evaluation: AUROC/AUPR/FPR95 for detecting wrong answers and ambiguous questions (bootstrap CIs), aleatoric-epistemic correlation, aleatoric-epistemic scatter plots, weighting sensitivity.

## Usage (GPU / Colab)
```bash
pip install -r requirements.txt
python scripts/run_experiment.py --preset small --dataset ambigqa     # 12 questions: tune c0 / eta / lr / penalty by hand here
python scripts/run_experiment.py --preset full --dataset ambigqa      # N questions (--n-questions; chosen by compute budget)
python scripts/analyze.py results/ambigqa_full.jsonl
python -m pytest -q                                                   # CPU tests, tiny random model
```
Runs resume automatically (finished question ids are skipped).

## Reading the analysis output
- `K` is a baseline score on purpose: wrong answers add candidates (model samples that match no dataset answer), so the number of candidates is confounded with correctness. A score only counts as informative if it beats both `maxprob_unc` and `K` (see `dAUROC_vs_maxprob`, paired bootstrap).
- `adversary diagnostics`: if `collapsed_frac` is near 1 and `achieved_conf_mean` near 1, the adversaries became one-hot and the penalty did not hold them. Then `A_epistemic` is about ln K and `B_epistemic` is saturated. Increase `--c0` / `--eta` or lower `--lr`.
- Every AmbigQA*/MAQA* question has at least two valid answers, so ambiguity *detection* is not defined; use agreement with the entropy of the dataset target distribution instead.

## Status / honest caveats
- Tests run on CPU with a tiny random Qwen2 model and a character tokenizer. **Nothing has been run with real Qwen3.5 or the real datasets.** Check first: model loading (Qwen3.5 is multimodal and needs a recent `transformers`; fall back with `--model Qwen/Qwen3-0.6B`), `peft` `all-linear` target modules on the hybrid layers, and `parse_item` against `ds[0]` (`quam_nlg/data.py`, `PROB_KEYS`).
- Penalty and trajectory rules follow the official code (read 2026-12-19). Deliberate differences: LoRA instead of full fine-tuning, one calibration mini-batch per step, sequence log-likelihoods as logits.
- Runtime is not measured: cost per question is about K models x steps x (K + calibration batch) forward/backward passes.
- The small run balances questions by greedy correctness (selection bias; use it only as a direction check).
- The validity of model answers is judged by string matching against dataset answers, which is noisy (a correct paraphrase counts as wrong).

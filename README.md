# Penalty Optimization for Uncertainty Estimation in NLG (BSc Thesis Code)

Code and experimental results for the BSc thesis *"Applying Penalty Optimization to Uncertainty Estimation in Natural Language Generation"* (Johannes Kepler University Linz, Institute for Machine Learning, December 2026). Author: Vladyslav Marynenko. Supervisor: Mykyta Ielanskyi.

The code adapts Quantification of Uncertainty with Adversarial Models (QUAM) to answer-level predictions of a small language model (`Qwen/Qwen3.5-0.8B`) on `AmbigQA*` (`ttomov/ambigqa_star`, training split, 4,377 questions, downloaded automatically from the Hugging Face hub). `MAQA*` is supported by the loader but was not evaluated in the thesis.

## Method
1. **Prompt:** a fixed instruction + 4 hand-written few-shot QA pairs (`quam_nlg/prompts.py`) + the question.
2. **Candidates (`K = 4`, fixed):** up to 3 valid dataset answers + the model's greedy answer (marked *invalid* if it matches no dataset answer) + 1 temperature sample (temperature 1.0, top-p 0.95, same rule) + random distractor answers from other questions if fewer than 4 remain. Fixing `K` prevents candidate-count label leakage (a variable `K` alone separated wrong from correct answers with AUROC 0.785 in an initial run).
3. **Reference distribution:** each candidate is scored by the mean log-likelihood of its tokens (`" answer\n"`) under the frozen base model; `p0 = softmax_k(s_k)`.
4. **Adversarial optimization:** for each candidate `j`, a fresh LoRA adapter (`r = 8`, `alpha = 16`, no dropout, all linear layers, AdamW, no weight decay) minimizes `-log p_theta(j | x) + c_t * P(theta)`, with `c_t = c0 * eta^(floor(t / u))`. The calibration loss `L_cal` is the leave-one-out NLL on the 4 few-shot examples (mini-batch size 2). Penalties (`--penalty`):
   - `quam`: official QUAM, one-sided: `L_cal(theta) - L_cal(theta_0)`
   - `quam_abs`: main setting, symmetric deviation: `|L_cal(theta) - L_cal(theta_0)|`
   - `kl`: mean token-level `KL(p_theta0 || p_theta)` at the answer positions of the calibration batch
   - `quam_hinge`: one-sided hinge (pilot only)
   - unconstrained control: `--c0 0`
5. **Trajectory combination and uncertainty:** the stored trajectories are combined with `last` (main tables), `best`, `softmax_loss` (temperature `tau`), or `uniform`; Setting A and Setting B decompositions are computed (Setting B is QUAM's formulation). Baselines: `1 - max_k p0(k)` and `H(p0)`.
6. **Evaluation:** wrong-answer detection (event: the highest-probability candidate under `p0` is invalid) with 2,000-resample bootstrap CIs and paired bootstrap differences against max-probability; correlation with the entropy of the target answer distribution; aleatoric-epistemic correlation and scatter plots; trajectory-weighting sensitivity; adversary collapse diagnostics. `analyze.py` also reports AUPR and FPR@95TPR; the thesis reports AUROC.

## Installation
Unpinned installs can pull incompatible versions. Install the remaining packages from `requirements.txt` and pin the tested versions of `transformers` and `peft`:
```bash
pip install -r requirements.txt
pip install "transformers==5.27.1" "peft==0.22.0"
```

If you hit a `torchao` import error, uninstall it:
```bash
pip uninstall -y torchao
```

The thesis runs used `torch 2.11.0`, `transformers 5.27.1`, and `peft 0.22.0` on Kaggle (2 x NVIDIA T4, one process per GPU, seed 0). Pinning `transformers==5.27.1` and `peft==0.22.0` directly in `requirements.txt` is recommended for reproducible installs. A GPU is needed for the experiments; the unit tests run on CPU.

## Usage
All results in the thesis come from `scripts/run_experiment.py`. Each run writes one JSON record per question to the `--out` file and, at the end, a `<out>.config.json` with the settings and library versions. The script can be resumed: questions already in the output file are skipped.

```bash
# Pilot (12 balanced questions, variable K with --max-candidates 4), e.g. the no-penalty control
python scripts/run_experiment.py --preset small --dataset ambigqa --penalty quam_abs --c0 0 --eta 1.0 \
  --lr 1e-4 --score mean --n-samples 1 --max-candidates 4 --steps 20 --out results/abs_lr1e4_c0.jsonl

# Main run: absolute penalty, K = 4, 128 questions
python scripts/run_experiment.py --preset full --dataset ambigqa --fixed-k 4 --max-candidates 4 \
  --n-samples 1 --steps 20 --lr 1e-4 --score mean --n-questions 128 \
  --penalty quam_abs --c0 50 --eta 1.0 --out results/main_k4.jsonl

# KL run: same settings as the main run with --penalty kl
python scripts/run_experiment.py --preset full --dataset ambigqa --fixed-k 4 --max-candidates 4 \
  --n-samples 1 --steps 20 --lr 1e-4 --score mean --n-questions 128 \
  --penalty kl --c0 50 --eta 1.0 --out results/kl_k4.jsonl

# No-penalty control (first 64 questions): same as the main run with --c0 0 --n-questions 64 --out results/c0_k4.jsonl
#   (held-out 64 questions c0_new_a.jsonl / c0_new_b.jsonl: use --start to skip the first 64 questions, split across GPUs)
# Official linear penalty (first 64 questions): same as the main run with --penalty quam --n-questions 64 --out results/linear_k4.jsonl
# lr 1e-6 pilot (16 questions, both quam_abs and kl): --lr 1e-6 --steps 80 --n-questions 16

# --start N skips the first N questions of the shuffled list; use it with --n-questions to split
# disjoint ranges across GPUs (e.g. --start 0 --n-questions 64 and --start 64 --n-questions 64).

# Analyze a result file (duplicates from restarted runs are removed, keeping the first record per question)
python scripts/analyze.py results/main_k4.jsonl

# Tables and figures of the thesis
python scripts/make_report_assets.py --run abs=results/main_k4.jsonl --run kl=results/kl_k4.jsonl --out report_assets

# CPU unit tests (tiny random model)
python -m pytest -q
```
Important: the script defaults (`--penalty quam --c0 1 --eta 1.15 --lr 2e-3 --score sum`) are not the thesis settings. Use the flags above.

## Result files (`results/`)
| File | Content |
|---|---|
| `main_k4.jsonl` | main run, absolute penalty, `K = 4`, 128 questions (`T = 20`, `lr = 1e-4`, `c0 = 50`, `eta = 1.0`) |
| `kl_k4.jsonl` | KL-penalty run, same 128 questions, `K = 4` (`T = 20`, `lr = 1e-4`, `c0 = 50`, `eta = 1.0`) |
| `c0_k4.jsonl`, `c0_new_a.jsonl`, `c0_new_b.jsonl` | no-penalty control (`c0 = 0`, `K = 4`): first 64 questions and the 64 held-out questions |
| `linear_k4.jsonl` | official linear penalty (`K = 4`), first 64 questions |
| `kl_small.jsonl` | KL pilot, T=10, lr=5e-4 (variable `K`) |
| `abs_lr1e4.jsonl`, `abs_lr1e4_c0.jsonl`, `abs_lr2e5.jsonl`, `abs_lr1e6_s80.jsonl`, `kl_lr1e6_s80.jsonl` | 12-/16-question pilot runs (Table 5.1 of the thesis) |
| `main_abs.jsonl` | early 64-question run with variable `K` (candidate-count leakage); not used in the thesis tables |

## Notes and caveats
- The per-run `.config.json` files were not archived in this repository (only the `.jsonl` files were saved). The settings are given in the commands above and in Section 4.2 of the thesis.
- Several result files were produced by restarted runs and contain duplicate records for some questions; `load_records` keeps the first record per question and prints how many were dropped.
- The distractors of the candidate sets are drawn from a sequential random generator, so candidate sets depend on the processing order and can differ slightly if a run is split or resumed differently.
- Labels ("wrong answer") use string matching against the dataset answers; a correct paraphrase can be labeled wrong. No manual check was done.
- The thesis reports mostly negative results: with a constraint on the adversaries the epistemic scores were at chance level for wrong-answer detection. See the thesis for the limitations.
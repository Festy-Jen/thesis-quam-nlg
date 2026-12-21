"""Run the LoRA penalty-optimisation experiment. Presets: small (quick check) and full."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from quam_nlg.adversarial import AdvConfig, build_lora_model
from quam_nlg.data import answers_match, load_custom_items, load_items
from quam_nlg.lm import Scorer, load_model_and_tokenizer
from quam_nlg.pipeline import build_candidates, run_questions, select_balanced
from quam_nlg.prompts import build_prompt

PRESETS = {"small": dict(n_questions=12, steps=15, balance=True, pool=48),
           "full": dict(n_questions=128,  # default only; set by compute budget via --n-questions
                     steps=25, balance=False, pool=128)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--dataset", choices=("ambigqa", "maqa", "custom"), default="ambigqa")
    ap.add_argument("--items-file", type=Path, default=None, help="questions .jsonl for --dataset custom (e.g. data/known_truth.jsonl)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-questions", type=int); ap.add_argument("--steps", type=int)
    ap.add_argument("--c0", type=float, default=1.0); ap.add_argument("--eta", type=float, default=1.15)
    ap.add_argument("--c-schedule", choices=("exp", "lin"), default="exp"); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--penalty", choices=("quam", "quam_hinge", "quam_abs", "kl"), default="quam")
    ap.add_argument("--score", choices=("sum", "mean"), default="sum")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=3, help="model temperature samples added as candidates")
    ap.add_argument("--max-candidates", type=int, default=6)
    ap.add_argument("--fixed-k", type=int, default=None, help="pad/cap every question to exactly K candidates (removes the K confound)")
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="skip the first START questions of the shuffled list (to split a run over GPUs or to run on new questions)")
    a = ap.parse_args(argv)
    p = PRESETS[a.preset]
    n = a.n_questions or p["n_questions"]
    cfg = AdvConfig(steps=a.steps or p["steps"], lr=a.lr, c0=a.c0, eta=a.eta, c_schedule=a.c_schedule,
                    penalty=a.penalty, score=a.score, lora_r=a.lora_r, seed=a.seed)
    out = a.out or Path("results") / f"{a.dataset}_{a.preset}.jsonl"
    torch.manual_seed(a.seed)
    items = load_custom_items(a.items_file) if a.dataset == "custom" else load_items(a.dataset, limit=None)
    import random
    random.Random(a.seed).shuffle(items)
    items = items[: max(p["pool"], n + a.start)]
    model, tok, dev = load_model_and_tokenizer(a.model)
    scorer = Scorer(model, tok, dev)
    if p["balance"]:  # pick questions where greedy is wrong and right (small run only)
        flags = []  # True = greedy answer matches a dataset answer
        for it in items:
            g = scorer.greedy(build_prompt(it.question, cfg.n_shots))
            flags.append(any(answers_match(g, x) for x in it.answers))
        items = [items[i] for i in select_balanced(flags, n, a.seed)]
    else:
        items = items[a.start:a.start + n]
    peft_model = build_lora_model(model, cfg)
    run_questions(items, scorer, peft_model, cfg, out, a.n_samples, a.distractors, a.fixed_k or a.max_candidates, seed=a.seed, fixed_k=a.fixed_k)
    import transformers, peft
    Path(str(out) + ".config.json").write_text(json.dumps({**cfg.to_dict(), "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}, "n_samples": a.n_samples, "fixed_k": a.fixed_k, "max_candidates": a.max_candidates, "model": a.model, "dataset": a.dataset,
                                                           "preset": a.preset, "n_questions": n}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()

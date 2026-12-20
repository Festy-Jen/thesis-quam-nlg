"""Per-question experiment pipeline: candidates -> reference -> adversarial LoRA search -> record."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .adversarial import AdvConfig, AdversarialSearch
from .data import QAItem, answers_match
from .prompts import build_prompt


def build_candidates(item: QAItem, greedy: str, max_candidates: int = 6, samples: list[str] | None = None,
                     distractors: list[str] | None = None):
    """Candidate answers: dataset answers (valid) + the model's greedy answer + its own temperature samples
    (+ optional distractors). Model-generated answers that match no dataset answer are labelled *invalid*, which
    is where wrong answers come from. Returns (answers, valid flags, is_greedy flags).
    Dataset answers are truncated to max_candidates - 1 so that at least the greedy answer fits."""
    answers = list(item.answers[: max(1, max_candidates - 1)])
    valid = [True] * len(answers)
    is_greedy = [False] * len(answers)

    def add(text, is_g):
        if not text:
            return
        match = next((i for i, a in enumerate(answers) if answers_match(a, text)), None)
        if match is not None:
            is_greedy[match] = is_greedy[match] or is_g
        elif len(answers) < max_candidates or is_g:
            answers.append(text); valid.append(False); is_greedy.append(is_g)

    add(greedy, True)
    for s in samples or []:
        add(s, False)
    for d in distractors or []:
        add(d, False)
    return answers, valid, is_greedy


def select_balanced(flags: list[bool], n: int, seed: int = 0) -> list[int]:
    """Pick n indices with ~half greedy-wrong (flag False) and half greedy-correct (True)."""
    rng = random.Random(seed)
    wrong = [i for i, f in enumerate(flags) if not f]
    right = [i for i, f in enumerate(flags) if f]
    rng.shuffle(wrong); rng.shuffle(right)
    chosen = wrong[: n // 2] + right[: n - n // 2]
    for i in wrong[n // 2:] + right[n - n // 2:]:   # top up if one group is short
        if len(chosen) >= n:
            break
        chosen.append(i)
    return sorted(chosen[:n])


def run_questions(items: list[QAItem], scorer, peft_model, cfg: AdvConfig, out_path: Path,
                  n_samples: int = 3, n_distractors: int = 0, max_candidates: int = 6, seed: int = 0, log=print,
                  fixed_k: int | None = None) -> None:
    """Append one JSON line per question; resumes if out_path already has entries."""
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["uid"] for l in out_path.read_text().splitlines() if l.strip()}
    search = AdversarialSearch(peft_model, scorer, cfg)
    rng = random.Random(seed)
    for n, item in enumerate(items):
        if out_path.exists():  # guard against a second process writing to the same file
            done = {json.loads(l)["uid"] for l in out_path.read_text().splitlines() if l.strip()}
        if item.uid in done:
            continue
        prompt = build_prompt(item.question, cfg.n_shots)
        with peft_model.disable_adapter():
            greedy = scorer.greedy(prompt)
        pool = [a for other in rng.sample(items, min(len(items), 6)) if other.uid != item.uid for a in other.answers[:1]]
        with peft_model.disable_adapter():
            samples = scorer.sample(prompt, n_samples)
        answers, valid, is_greedy = build_candidates(item, greedy, max_candidates, samples, pool[:n_distractors])
        if fixed_k:  # equal number of candidates for every question (removes the K confound): pad with distractors
            others = [a for o in rng.sample(items, min(len(items), 8 * fixed_k)) if o.uid != item.uid for a in o.answers[:1]]
            for d in others:
                if len(answers) >= fixed_k:
                    break
                if not any(answers_match(d, a) for a in answers):
                    answers.append(d); valid.append(False); is_greedy.append(False)
        if len(answers) < 2 or (fixed_k and len(answers) != fixed_k):
            log(f"skip {item.uid}: {len(answers)} candidates"); continue
        n_ds = min(len(item.answers), max(1, max_candidates - 1))  # dataset answers come first in `answers`
        target = item.probs[:n_ds] if item.probs else None
        res = search.run(prompt, answers)
        rec = {"uid": item.uid, "question": item.question, "answers": answers, "valid": valid,
               "is_greedy": is_greedy, "n_valid": int(sum(valid)), "target_probs": target,
               "greedy": greedy, "samples": samples, "p0": res["p0"].tolist(), "Q": res["Q"].tolist(),
               "cal_loss": res["cal_loss"].tolist(), "cal_delta": res["cal_delta"].tolist(), "cal_kl": res["cal_kl"].tolist(),
               "obj": res["obj"].tolist(), "config": cfg.to_dict()}
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"[{n + 1}/{len(items)}] {item.uid} K={len(answers)} greedy={greedy!r}")

"""Dataset loading and answer normalisation for MAQA* / AmbigQA*.

The field layout of ttomov/maqa_star and ttomov/ambigqa_star was only known from the
practical-work notebook (``rephrased_question``, ``answers``). ``parse_item`` is
therefore tolerant: it looks for optional per-answer probabilities under several names.
Adapt ``PROB_KEYS`` after inspecting ``ds[0]``.
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

DATASET_IDS = {"ambigqa": "ttomov/ambigqa_star", "maqa": "ttomov/maqa_star"}  # "custom": local file via --items-file
QUESTION_KEYS = ("rephrased_question", "question")
PROB_KEYS = ("probs", "probabilities", "answer_probs", "answer_probabilities", "weights", "distribution")


@dataclass
class QAItem:
    uid: str
    question: str
    answers: list[str]
    probs: list[float] | None = None
    extra: dict = field(default_factory=dict)


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: lowercase, strip punctuation and articles."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answers_match(a: str, b: str, loose: bool = True) -> bool:
    """Normalised exact match; if `loose`, also containment of one answer in the other
    (only when the shorter has >= 3 characters), e.g. 'Barack Obama' vs 'Obama'."""
    na, nb = normalize_answer(a), normalize_answer(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = sorted((na, nb), key=len)
    return loose and len(short) >= 3 and f" {short} " in f" {long_} "


def parse_item(raw: dict, index: int) -> QAItem:
    question = next((raw[k] for k in QUESTION_KEYS if k in raw and raw[k]), None)
    if question is None:
        raise KeyError(f"No question field among {QUESTION_KEYS}; keys: {list(raw)}")
    if "answers" not in raw:
        raise KeyError(f"No 'answers' field; keys: {list(raw)}")
    answers = [a[0] if isinstance(a, (list, tuple)) else a for a in raw["answers"]]
    probs = None
    for key in PROB_KEYS:
        if key in raw and raw[key] is not None and len(raw[key]) == len(answers):
            probs = [float(p) for p in raw[key]]
            break
    # De-duplicate answers after normalisation, keeping order (and summing probabilities).
    seen: dict[str, int] = {}
    out_a: list[str] = []
    out_p: list[float] = []
    for i, a in enumerate(answers):
        a = str(a).strip()
        n = normalize_answer(a)
        if not n:
            continue
        if n in seen:
            if probs is not None:
                out_p[seen[n]] += probs[i]
            continue
        seen[n] = len(out_a)
        out_a.append(a)
        if probs is not None:
            out_p.append(probs[i])
    uid = str(raw.get("id", raw.get("uid", index)))
    return QAItem(uid=uid, question=str(question).strip(), answers=out_a,
                  probs=out_p if probs is not None else None)


def load_items(dataset: str, split: str = "train", limit: int | None = None) -> list[QAItem]:
    """Load from the Hugging Face hub (needs internet; run in Colab)."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_IDS[dataset], split=split)
    n = len(ds) if limit is None else min(limit, len(ds))
    items = []
    for i in range(n):
        item = parse_item(ds[i], i)
        if item.answers:
            items.append(item)
    return items


def load_custom_items(path) -> list[QAItem]:
    """Load questions from a local .jsonl file with fields uid, question and answers (a list, possibly empty:
    a question without a valid answer is allowed, e.g. an invented entity). Used for the known-truth control."""
    import json
    from pathlib import Path

    items = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        probs = r.get("probs")
        items.append(QAItem(uid=str(r["uid"]), question=r["question"], answers=list(r.get("answers", [])),
                            probs=list(probs) if probs else None, extra={"group": r.get("group")}))
    return items

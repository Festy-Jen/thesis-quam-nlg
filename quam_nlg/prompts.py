"""Few-shot prompt construction. Few-shot examples fix the output format
(short answer, terminated by a newline) and double as the calibration set that
the penalty term is evaluated on."""
from __future__ import annotations

INSTRUCTION = "Answer each question with a short answer.\n\n"

# Hand-written, unambiguous trivia pairs (not taken from the evaluation datasets).
SHOTS: list[tuple[str, str]] = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the chemical symbol for gold?", "Au"),
    ("In which year did World War II end?", "1945"),
    ("What is the largest planet in the Solar System?", "Jupiter"),
    ("Which element has atomic number 1?", "Hydrogen"),
    ("What is the longest river in Africa?", "The Nile"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
]


def format_qa(question: str, answer: str | None = None) -> str:
    text = f"Question: {question}\nAnswer:"
    if answer is not None:
        text += f" {answer}\n\n"
    return text


def build_prefix(n_shots: int, exclude: int | None = None) -> str:
    shots = [s for i, s in enumerate(SHOTS[: max(n_shots, 0)]) if i != exclude]
    return INSTRUCTION + "".join(format_qa(q, a) for q, a in shots)


def build_prompt(question: str, n_shots: int) -> str:
    return build_prefix(n_shots) + format_qa(question)


def answer_suffix(answer: str) -> str:
    """The scored continuation: leading space, the answer and a newline terminator."""
    return f" {answer.strip()}\n"


def calibration_pairs(n_shots: int, n_cal: int) -> list[tuple[str, str]]:
    """(prompt, answer_suffix) pairs on which the penalty is measured."""
    pairs = []
    for i, (q, a) in enumerate(SHOTS[:n_cal]):
        pairs.append((build_prefix(n_shots, exclude=i) + format_qa(q), answer_suffix(a)))
    return pairs

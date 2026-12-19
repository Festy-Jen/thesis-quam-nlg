"""Model loading, answer scoring and greedy decoding."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def load_model_and_tokenizer(model_id: str, dtype: str = "auto", device: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype == "auto":
        torch_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if device == "cuda" else torch.float32)
    else:
        torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    except (ValueError, KeyError):  # multimodal checkpoints (e.g. Qwen3.5) may need this class
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def first_line(text: str) -> str:
    """First non-empty line (models sometimes start with a blank line)."""
    return next((ln.strip() for ln in text.split("\n") if ln.strip()), "")


class Scorer:
    """Computes log-probabilities of answer continuations given prompts.

    Prompt and answer are tokenised separately and concatenated, so token
    boundaries are identical for every candidate. Sequences are right-padded, which is
    safe for causal models. Only positions of the answer tokens are kept.
    """

    def __init__(self, model, tokenizer, device: str, micro_batch: int = 8):
        self.model, self.tokenizer, self.device, self.micro_batch = model, tokenizer, device, micro_batch
        self.pad_id = getattr(tokenizer, "pad_token_id", None)
        if self.pad_id is None:
            self.pad_id = getattr(tokenizer, "eos_token_id", None) or 0
        self._cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        if text not in self._cache:
            self._cache[text] = list(self.tokenizer.encode(text, add_special_tokens=False))
        return self._cache[text]

    def answer_logprobs(self, pairs: list[tuple[str, str]], grad: bool = False):
        """For each (prompt, answer): (log-softmax over vocab at the answer positions [La, V]
        in float32, answer token ids [La])."""
        out = []
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for start in range(0, len(pairs), self.micro_batch):
                chunk = pairs[start:start + self.micro_batch]
                seqs, spans = [], []
                for prompt, answer in chunk:
                    p, a = self.encode(prompt), self.encode(answer)
                    if not a:
                        raise ValueError(f"Empty answer tokenisation for {answer!r}")
                    seqs.append(p + a)
                    spans.append((len(p), len(a)))
                width = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
                mask = torch.zeros((len(seqs), width), dtype=torch.long)
                for i, s in enumerate(seqs):
                    ids[i, :len(s)] = torch.tensor(s)
                    mask[i, :len(s)] = 1
                logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
                for i, (lp, la) in enumerate(spans):
                    sel = logits[i, lp - 1: lp - 1 + la].float()
                    out.append((F.log_softmax(sel, dim=-1), torch.tensor(seqs[i][lp:lp + la], device=sel.device)))
        return out

    @staticmethod
    def token_logprobs(entry) -> torch.Tensor:
        logp, target = entry
        return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)

    def sequence_scores(self, pairs, grad: bool = False, mode: str = "sum") -> torch.Tensor:
        entries = self.answer_logprobs(pairs, grad=grad)
        toks = [self.token_logprobs(e) for e in entries]
        if mode == "sum":
            return torch.stack([t.sum() for t in toks])
        if mode == "mean":
            return torch.stack([t.mean() for t in toks])
        raise ValueError(f"Unknown score mode {mode!r}")

    @torch.no_grad()
    def greedy(self, prompt: str, max_new_tokens: int = 24) -> str:
        ids = torch.tensor([self.encode(prompt)], device=self.device)
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                  max_new_tokens=max_new_tokens, pad_token_id=self.pad_id)
        text = self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return first_line(text)

    @torch.no_grad()
    def sample(self, prompt: str, n: int, temperature: float = 1.0, max_new_tokens: int = 24) -> list[str]:
        """n temperature samples of the model's own short answers (first line only)."""
        if n <= 0:
            return []
        ids = torch.tensor([self.encode(prompt)], device=self.device)
        out = self.model.generate(input_ids=ids.repeat(n, 1), attention_mask=torch.ones(n, ids.shape[1], dtype=torch.long, device=self.device),
                                  do_sample=True, temperature=temperature, top_p=0.95,
                                  max_new_tokens=max_new_tokens, pad_token_id=self.pad_id)
        return [first_line(self.tokenizer.decode(o[ids.shape[1]:], skip_special_tokens=True)) for o in out]

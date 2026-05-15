from __future__ import annotations

import math
import re
import string
import unicodedata
from collections.abc import Sequence

from .data import Passage, QAExample


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def has_answer(answers: Sequence[str], passage_text: str) -> bool:
    doc = normalize(passage_text)
    for answer in answers:
        ans = normalize(answer)
        if ans and re.search(rf"\b{re.escape(ans)}\b", doc):
            return True
    return False


def hit_vector(example: QAExample, doc_ids: Sequence[str], passages: dict[str, Passage]) -> list[bool]:
    hits = []
    for pid in doc_ids:
        passage = passages.get(str(pid))
        hits.append(bool(passage and has_answer(example.answers, passage.text)))
    return hits


def recall_at_k(examples: Sequence[QAExample], ranked_ids: Sequence[Sequence[str]], passages: dict[str, Passage], ks: Sequence[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        ok = 0
        for ex, ids in zip(examples, ranked_ids):
            if any(hit_vector(ex, ids[:k], passages)):
                ok += 1
        out[f"Hit@{k}"] = ok / max(1, len(examples))
    return out


def mrr_at_k(examples: Sequence[QAExample], ranked_ids: Sequence[Sequence[str]], passages: dict[str, Passage], k: int) -> float:
    total = 0.0
    for ex, ids in zip(examples, ranked_ids):
        for rank, hit in enumerate(hit_vector(ex, ids[:k], passages), start=1):
            if hit:
                total += 1.0 / rank
                break
    return total / max(1, len(examples))


def ndcg_at_k(examples: Sequence[QAExample], ranked_ids: Sequence[Sequence[str]], passages: dict[str, Passage], k: int) -> float:
    # Binary relevance via has-answer. Single-relevance IDCG@k = 1/log2(2) = 1,
    # so nDCG@k reduces to DCG@k with at most one hit counted; for safety we
    # compute the general form.
    total = 0.0
    for ex, ids in zip(examples, ranked_ids):
        hits = hit_vector(ex, ids[:k], passages)
        dcg = sum((1.0 / math.log2(rank + 1)) for rank, h in enumerate(hits, start=1) if h)
        num_rel = sum(hits)
        idcg = sum((1.0 / math.log2(rank + 1)) for rank in range(1, num_rel + 1))
        total += (dcg / idcg) if idcg > 0 else 0.0
    return total / max(1, len(examples))


def compute_metrics(
    examples: Sequence[QAExample],
    ranked_ids: Sequence[Sequence[str]],
    passages: dict[str, Passage],
    ks: Sequence[int],
    mrr_k: int = 10,
    ndcg_k: int = 10,
) -> dict[str, float]:
    """Compute Hit@k / Recall@k / MRR@k / nDCG@k for OpenQA-style retrieval.

    Hit@k and Recall@k are identical under has-answer binary relevance and are
    both reported for paper-style readability.
    """
    out: dict[str, float] = {}
    for k in ks:
        ok = 0
        for ex, ids in zip(examples, ranked_ids):
            if any(hit_vector(ex, ids[:k], passages)):
                ok += 1
        rate = ok / max(1, len(examples))
        out[f"Hit@{k}"] = rate
        out[f"Recall@{k}"] = rate
    out[f"MRR@{mrr_k}"] = mrr_at_k(examples, ranked_ids, passages, mrr_k)
    out[f"nDCG@{ndcg_k}"] = ndcg_at_k(examples, ranked_ids, passages, ndcg_k)
    return out


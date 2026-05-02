from __future__ import annotations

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


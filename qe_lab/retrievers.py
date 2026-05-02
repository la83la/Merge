from __future__ import annotations

import os
import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .data import Passage


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        ...


@dataclass
class PyseriniBM25Retriever:
    index_name: str
    use_rm3: bool = False
    pyserini_cache: str | None = None

    def __post_init__(self) -> None:
        if self.pyserini_cache:
            os.environ["PYSERINI_CACHE"] = self.pyserini_cache
        from pyserini.search.lucene import LuceneSearcher

        self._searcher = LuceneSearcher(self.index_name)
        if self.use_rm3:
            self._searcher.set_rm3()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(hit.docid, float(hit.score)) for hit in self._searcher.search(query, k=k)]


@dataclass
class InMemoryBM25Retriever:
    """Small fallback retriever for smoke tests; not for paper reproduction."""

    passages: dict[str, Passage]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self._ids = list(self.passages.keys())
        self._tokenized = [self._tok(self.passages[pid].title + " " + self.passages[pid].text) for pid in self._ids]
        self._doc_len = [len(doc) for doc in self._tokenized]
        self._avgdl = sum(self._doc_len) / max(1, len(self._doc_len))
        self._tf = [Counter(doc) for doc in self._tokenized]
        df: Counter[str] = Counter()
        for doc in self._tokenized:
            df.update(set(doc))
        n_docs = len(self._tokenized)
        self._idf = {term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    @staticmethod
    def _tok(text: str) -> list[str]:
        return text.lower().split()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        query_terms = self._tok(query)
        scores = []
        for idx, tf in enumerate(self._tf):
            score = 0.0
            dl = self._doc_len[idx]
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1e-9))
                score += self._idf.get(term, 0.0) * (freq * (self.k1 + 1)) / denom
            scores.append(score)
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)[:k]
        return [(pid, float(score)) for pid, score in ranked]


def format_docs(results: list[tuple[str, float]], passages: dict[str, Passage], max_chars_per_doc: int = 900) -> str:
    chunks = []
    for rank, (pid, score) in enumerate(results, start=1):
        passage = passages.get(str(pid))
        if not passage:
            continue
        text = passage.text[:max_chars_per_doc]
        title = passage.title
        chunks.append(f"[Doc {rank}] id={pid} score={score:.4f}\nTitle: {title}\nText: {text}")
    return "\n\n".join(chunks)

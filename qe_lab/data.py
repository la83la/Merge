from __future__ import annotations

import ast
import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class QAExample:
    qid: str
    question: str
    answers: list[str]


@dataclass(frozen=True)
class Passage:
    pid: str
    text: str
    title: str = ""


def read_openqa(path: str | Path, dataset_name: str | None = None) -> list[QAExample]:
    """Read OpenQA data from TSV/CSV or JSON.

    Supported row formats:
    - question<TAB>['answer1', 'answer2']
    - qid<TAB>question<TAB>['answer1', 'answer2']
    - JSON list with question and answers fields.
    """
    path = Path(path)
    name = dataset_name or path.stem
    if path.suffix.lower() == ".json":
        with path.open() as f:
            raw = json.load(f)
        examples = []
        for i, row in enumerate(raw):
            qid = str(row.get("id") or row.get("qid") or f"{name}-{i}")
            answers = row.get("answers") or row.get("answer") or []
            if isinstance(answers, str):
                answers = [answers]
            examples.append(QAExample(qid=qid, question=row["question"], answers=list(answers)))
        return examples

    examples: list[QAExample] = []
    with path.open() as f:
        reader = csv.reader(f, delimiter="\t")
        for i, row in enumerate(reader):
            if not row:
                continue
            if len(row) == 2:
                qid = f"{name}-{i}"
                question, answers_raw = row
            elif len(row) >= 3:
                qid, question, answers_raw = row[0], row[1], row[2]
            else:
                raise ValueError(f"Unsupported QA row at {path}:{i + 1}: {row}")
            try:
                answers = ast.literal_eval(answers_raw)
            except Exception:
                answers = [answers_raw]
            if isinstance(answers, str):
                answers = [answers]
            examples.append(QAExample(qid=str(qid), question=question, answers=list(answers)))
    return examples


def read_passages(path: str | Path) -> dict[str, Passage]:
    """Read DPR-style passages: id<TAB>text<TAB>title, optionally gzipped."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    passages: dict[str, Passage] = {}
    with opener(path, "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0] == "id":
                continue
            if len(row) < 2:
                continue
            pid = row[0]
            text = row[1]
            title = row[2] if len(row) > 2 else ""
            passages[pid] = Passage(pid=pid, text=text, title=title)
    return passages


def batched(items: list[QAExample], batch_size: int) -> Iterable[list[QAExample]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path


NAME_MAP = {
    "nq": "nq-test.csv",
    "trivia": "trivia-test.csv",
    "webq": "webq-test.csv",
}


def parse_answers(raw: str) -> list[str]:
    raw = raw.strip()
    try:
        value = ast.literal_eval(raw)
    except Exception:
        value = raw
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def read_any(path: Path) -> list[tuple[str, list[str]]]:
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        rows = []
        for item in data:
            answers = item.get("answers") or item.get("answer") or []
            if isinstance(answers, str):
                answers = [answers]
            rows.append((item["question"], [str(a) for a in answers]))
        return rows

    rows = []
    with path.open() as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if len(row) == 2:
                question, answers_raw = row
            elif len(row) >= 3:
                question, answers_raw = row[1], row[2]
            else:
                continue
            rows.append((question, parse_answers(answers_raw)))
    return rows


def find_dataset_file(input_root: Path, dataset: str) -> Path:
    patterns = [
        f"**/*{dataset}*test*.csv",
        f"**/*{dataset}*test*.tsv",
        f"**/*{dataset}*test*.json",
        f"**/*{dataset}*dev*.csv",
        f"**/*{dataset}*dev*.tsv",
        f"**/*{dataset}*dev*.json",
        f"**/*{dataset}*.csv",
        f"**/*{dataset}*.tsv",
        f"**/*{dataset}*.json",
    ]
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(input_root.glob(pattern))
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"Could not find DPR QA file for {dataset} under {input_root}")
    candidates.sort(key=lambda p: (len(p.parts), len(p.name), str(p)))
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for dataset, out_name in NAME_MAP.items():
        src = find_dataset_file(input_root, dataset)
        rows = read_any(src)
        out_path = output_dir / out_name
        with out_path.open("w") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            for question, answers in rows:
                writer.writerow([question, repr(answers)])
        manifest[dataset] = {"source": str(src), "output": str(out_path), "count": len(rows)}

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


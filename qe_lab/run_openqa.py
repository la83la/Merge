from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import read_openqa, read_passages
from .llm import build_llm
from .methods import MethodConfig, run_method
from .metrics import compute_metrics
from .retrievers import InMemoryBM25Retriever, PyseriniBM25Retriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenQA query expansion retrieval experiments.")
    parser.add_argument("--qa_file", required=True, help="NQ/TriviaQA/WebQ file: TSV or JSON.")
    parser.add_argument("--ctx_file", required=True, help="DPR-style passages TSV/GZ.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", required=True, choices=["bm25", "rm3", "q2d", "q2d_prf", "hyde", "rar", "agr", "mmlf", "exp4fuse"])
    parser.add_argument("--index_name", help="Pyserini Lucene index path/name. If omitted, --in_memory_bm25 is required.")
    parser.add_argument("--in_memory_bm25", action="store_true", help="Use small in-memory BM25 for smoke tests.")
    parser.add_argument("--use_rm3", action="store_true", help="Enable RM3 in Pyserini retriever.")
    parser.add_argument("--pyserini_cache")
    parser.add_argument("--n_docs", type=int, default=100)
    parser.add_argument("--prf_docs", type=int, default=3)
    parser.add_argument("--num_expansions", type=int, default=3)
    parser.add_argument("--max_examples", type=int)
    parser.add_argument("--ks", default="5,20,100")
    parser.add_argument("--mrr_k", type=int, default=10)
    parser.add_argument("--ndcg_k", type=int, default=10)
    parser.add_argument("--llm_provider", default="echo", choices=["echo", "hf", "huggingface", "openai", "vllm"])
    parser.add_argument("--llm_model")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--doc_struct", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = read_openqa(args.qa_file)
    if args.max_examples:
        examples = examples[: args.max_examples]
    passages = read_passages(args.ctx_file)

    if args.in_memory_bm25:
        retriever = InMemoryBM25Retriever(passages)
    else:
        if not args.index_name:
            raise ValueError("--index_name is required unless --in_memory_bm25 is set")
        retriever = PyseriniBM25Retriever(args.index_name, use_rm3=args.use_rm3 or args.method == "rm3", pyserini_cache=args.pyserini_cache)

    llm = build_llm(args.llm_provider, args.llm_model, args.tensor_parallel_size)
    cfg = MethodConfig(
        name=args.method,
        n_docs=args.n_docs,
        prf_docs=args.prf_docs,
        num_expansions=args.num_expansions,
        doc_struct=args.doc_struct,
    )

    results = []
    ranked_ids = []
    for i, ex in enumerate(examples, start=1):
        output = run_method(cfg, ex.question, llm, retriever, passages)
        ranked_ids.append(output.ranked_doc_ids)
        results.append(
            {
                "qid": ex.qid,
                "question": ex.question,
                "answers": ex.answers,
                "final_query": output.final_query,
                "expansions": output.expansions,
                "ctxs": [{"id": pid, "rank": rank + 1} for rank, pid in enumerate(output.ranked_doc_ids)],
                "trace": output.traces,
            }
        )
        if i % 10 == 0:
            print(f"Processed {i}/{len(examples)}")

    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    metrics = compute_metrics(
        examples, ranked_ids, passages, ks, mrr_k=args.mrr_k, ndcg_k=args.ndcg_k
    )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

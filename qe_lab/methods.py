from __future__ import annotations

from dataclasses import dataclass

from . import prompts
from .fusion import reciprocal_rank_fusion
from .llm import LLMClient
from .retrievers import Retriever, format_docs
from .data import Passage


@dataclass
class MethodConfig:
    name: str
    n_docs: int = 100
    prf_docs: int = 3
    num_expansions: int = 3
    max_tokens: int = 256
    doc_struct: str = ""


@dataclass
class MethodOutput:
    final_query: str
    expansions: list[str]
    ranked_doc_ids: list[str]
    traces: dict[str, object]


def _retrieve_ids(retriever: Retriever, query: str, n_docs: int) -> list[str]:
    return [pid for pid, _ in retriever.search(query, n_docs)]


def run_method(
    cfg: MethodConfig,
    question: str,
    llm: LLMClient,
    retriever: Retriever,
    passages: dict[str, Passage],
) -> MethodOutput:
    name = cfg.name.lower()
    if name in {"bm25", "base"}:
        ids = _retrieve_ids(retriever, question, cfg.n_docs)
        return MethodOutput(question, [], ids, {"method": name})

    if name == "rm3":
        ids = _retrieve_ids(retriever, question, cfg.n_docs)
        return MethodOutput(question, [], ids, {"method": name, "note": "Use --use_rm3 on the retriever."})

    if name in {"q2d", "hyde"}:
        prompt = prompts.q2d(question) if name == "q2d" else prompts.hyde(question, cfg.doc_struct)
        expansions = llm.generate(prompt, n=cfg.num_expansions, temperature=0.8, max_tokens=cfg.max_tokens)
        final_query = question + "\n" + "\n".join(expansions)
        ids = _retrieve_ids(retriever, final_query, cfg.n_docs)
        return MethodOutput(final_query, expansions, ids, {"prompt": prompt})

    if name in {"q2d_prf", "rar"}:
        initial = retriever.search(question, cfg.prf_docs)
        docs = format_docs(initial, passages)
        prompt = prompts.q2d_prf(question, docs) if name == "q2d_prf" else prompts.rar(question, docs, cfg.doc_struct)
        expansions = llm.generate(prompt, n=cfg.num_expansions, temperature=0.8, max_tokens=cfg.max_tokens)
        final_query = question + "\n" + "\n".join(expansions)
        ids = _retrieve_ids(retriever, final_query, cfg.n_docs)
        return MethodOutput(final_query, expansions, ids, {"initial_doc_ids": [pid for pid, _ in initial], "prompt": prompt})

    if name == "agr":
        kw_prompt = prompts.agr_extract(question)
        keywords = llm.generate(kw_prompt, n=1, temperature=0.2, max_tokens=128)[0]
        analysis_prompt = prompts.agr_analyze(question, keywords)
        analysis = llm.generate(analysis_prompt, n=1, temperature=0.2, max_tokens=192)[0]

        gen1_prompt = prompts.agr_generate1(question, analysis, cfg.doc_struct)
        gen1 = llm.generate(gen1_prompt, n=cfg.num_expansions, temperature=0.8, max_tokens=cfg.max_tokens)

        reference_results = []
        for expansion in gen1:
            reference_results.extend(retriever.search(question + "\n" + expansion, cfg.prf_docs))
        reference_docs = format_docs(reference_results, passages)

        gen2_prompt = prompts.agr_generate2(question, reference_docs, cfg.doc_struct)
        gen2 = llm.generate(gen2_prompt, n=cfg.num_expansions, temperature=0.8, max_tokens=cfg.max_tokens)

        candidates = "\n\n".join(f"[Candidate {i + 1}]\n{text}" for i, text in enumerate(gen2))
        refine_prompt = prompts.agr_refine(question, candidates)
        refined = llm.generate(refine_prompt, n=1, temperature=0.2, max_tokens=cfg.max_tokens)[0]

        final_query = question + "\n" + refined
        ids = _retrieve_ids(retriever, final_query, cfg.n_docs)
        return MethodOutput(
            final_query,
            [*gen1, *gen2, refined],
            ids,
            {
                "keywords": keywords,
                "analysis": analysis,
                "reference_doc_ids": [pid for pid, _ in reference_results],
                "prompts": {
                    "extract": kw_prompt,
                    "analyze": analysis_prompt,
                    "generate1": gen1_prompt,
                    "generate2": gen2_prompt,
                    "refine": refine_prompt,
                },
            },
        )

    if name == "mmlf":
        sub_prompt = prompts.mmlf_subqueries(question)
        subqueries_raw = llm.generate(sub_prompt, n=1, temperature=0.7, max_tokens=192)[0]
        subqueries = [line.strip("- 0123456789.\t") for line in subqueries_raw.splitlines() if line.strip()]
        subqueries = subqueries[: cfg.num_expansions] or [question]
        rankings = []
        expansions = []
        for subq in subqueries:
            expansion = llm.generate(prompts.q2d(subq), n=1, temperature=0.8, max_tokens=cfg.max_tokens)[0]
            expansions.append(expansion)
            rankings.append(_retrieve_ids(retriever, subq + "\n" + expansion, cfg.n_docs))
        rankings.append(_retrieve_ids(retriever, question, cfg.n_docs))
        ids = reciprocal_rank_fusion(rankings, limit=cfg.n_docs)
        final_query = question + "\n" + "\n".join(expansions)
        return MethodOutput(final_query, expansions, ids, {"subqueries": subqueries, "prompt": sub_prompt})

    if name == "exp4fuse":
        expansion = llm.generate(prompts.hyde(question, cfg.doc_struct), n=1, temperature=0.8, max_tokens=cfg.max_tokens)[0]
        original_rank = _retrieve_ids(retriever, question, cfg.n_docs)
        expanded_rank = _retrieve_ids(retriever, question + "\n" + expansion, cfg.n_docs)
        ids = reciprocal_rank_fusion([original_rank, expanded_rank], limit=cfg.n_docs)
        return MethodOutput(question + "\n" + expansion, [expansion], ids, {"routes": ["original", "expanded"]})

    raise ValueError(f"Unsupported method: {cfg.name}")


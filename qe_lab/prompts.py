from __future__ import annotations


def q2d(query: str) -> str:
    return f"""Write a passage that answers the given query.
Return the passage only.

Query: {query}
Passage:"""


def q2d_prf(query: str, docs: str) -> str:
    return f"""Write a passage that answers the given query based on the context.
Return the passage only.

Context:
{docs}

Query: {query}
Passage:"""


def hyde(query: str, doc_struct: str = "") -> str:
    prefix = f"Given the document structures: {doc_struct}\n" if doc_struct else ""
    return f"""{prefix}Write a document that answers the following user query.
Return the document only.

Query: {query}
Document:"""


def rar(query: str, docs: str, doc_struct: str = "") -> str:
    prefix = f"Given the document structures: {doc_struct}\n" if doc_struct else ""
    return f"""{prefix}Given initially retrieved documents:
{docs}

Write a document that answers the following user query.
Return the document only.

Query: {query}
Document:"""


def agr_extract(query: str) -> str:
    return f"""Given the following user query, write a list of keywords.
Return the keywords only.

Query: {query}
Keywords:"""


def agr_analyze(query: str, keywords: str) -> str:
    return f"""Given the following user query and extracted keywords, do not answer the question.
Provide only the query analysis.

Query: {query}
Extracted keywords: {keywords}
Analysis:"""


def agr_generate1(query: str, analysis: str, doc_struct: str = "") -> str:
    prefix = f"Given the document structures: {doc_struct}\n" if doc_struct else ""
    return f"""{prefix}Given the query analysis, write a document that answers the user query.
Return the document only.

Query analysis: {analysis}
Query: {query}
Document:"""


def agr_generate2(query: str, docs: str, doc_struct: str = "") -> str:
    prefix = f"Given the document structures: {doc_struct}\n" if doc_struct else ""
    return f"""{prefix}Given initially retrieved documents:
{docs}

Write a document that answers the following user query.
Return the document only.

Query: {query}
Document:"""


def agr_refine(query: str, candidates: str) -> str:
    return f"""Given the candidate documents:
{candidates}

Evaluate the accuracy and reliability of each candidate document. Identify misinformation or incorrect facts.
Then write a correct document that best answers the following user query.
Return the document only.

Query: {query}
Document:"""


def mmlf_subqueries(query: str) -> str:
    return f"""Decompose the search intent into diverse focused sub-queries.
Return one sub-query per line and no extra text.

Query: {query}
Sub-queries:"""

def kar_parse(query: str, doc_struct: str) -> str:
    return f"""Given the document structures: {doc_struct}, identify named entities in the following user query.
Follow the document structures and write a document for each entity.

Query: {query}
Documents:"""


def kar_generate(query: str, triples: str, doc_struct: str) -> str:
    return f"""Given the document structures: {doc_struct} and retrieved textual and relational documents:
{triples}

Extract useful information that helps answer the following user query.
Then write a document that answers the query.
Return the document only.

Query: {query}
Document:"""


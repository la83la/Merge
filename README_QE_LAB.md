# QE Lab

This is a clean experiment scaffold for LLM query expansion research. It keeps
the original `AGR/` repository untouched and adds a reproducible CLI around
OpenQA retrieval experiments.

## Supported OpenQA baselines

- `bm25`
- `rm3`
- `q2d`
- `q2d_prf`
- `hyde`
- `rar`
- `agr`
- `mmlf`
- `exp4fuse`

## Quick smoke test

Use `--llm_provider echo` and `--in_memory_bm25` only for checking that the
pipeline works on a tiny local file. It is not a reproduction setting.

## Tiny local POC

Run a small Hugging Face model on tiny checked-in documents:

```bash
bash examples/openqa_poc_tiny.sh
```

This uses:

- `examples/poc_qa.tsv`
- `examples/poc_passages.tsv`
- `--in_memory_bm25`
- `--llm_provider hf --llm_model sshleifer/tiny-gpt2`

If you only want to verify the retrieval pipeline without loading a model,
switch the provider to `echo`.

## Reproduction-style run

```bash
python -m qe_lab.run_openqa \
  --method agr \
  --qa_file data/nq-test.csv \
  --ctx_file data/psgs_w100.tsv \
  --index_name wikipedia-dpr \
  --output_dir outputs/nq/agr \
  --llm_provider vllm \
  --llm_model /path-to-model/Mistral-7B-Instruct-v0.2 \
  --tensor_parallel_size 2 \
  --n_docs 100 \
  --prf_docs 3 \
  --num_expansions 10 \
  --ks 5,20,100
```

Outputs:

- `results.json`: per-query expansions, final query, ranked document ids, traces
- `metrics.json`: Hit@k
- `args.json`: run configuration

## Data formats

QA TSV:

```text
question<TAB>['answer1', 'answer2']
```

or:

```text
qid<TAB>question<TAB>['answer1', 'answer2']
```

Passages TSV:

```text
id<TAB>passage_text<TAB>title
```

## STaRK / KAR

`qe_lab/stark.py` is currently an extension point. KAR requires STaRK documents,
entity-node mappings, KG edges, and embedding indexes. Once those files are in
the workspace, implement:

1. LLM entity parsing.
2. Entity document retrieval.
3. h-hop KG neighbor propagation.
4. document-based relation filtering.
5. document triple construction.
6. knowledge-aware expansion and final retrieval.

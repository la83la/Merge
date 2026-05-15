#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"

"${PYTHON}" -m qe_lab.run_openqa \
  --method q2d \
  --qa_file examples/poc_qa.tsv \
  --ctx_file examples/poc_passages.tsv \
  --output_dir outputs/poc_tiny/q2d_hf \
  --in_memory_bm25 \
  --llm_provider hf \
  --llm_model sshleifer/tiny-gpt2 \
  --n_docs 3 \
  --prf_docs 2 \
  --num_expansions 1 \
  --ks 1,3 \
  --mrr_k 3 \
  --ndcg_k 3

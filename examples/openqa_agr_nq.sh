#!/usr/bin/env bash
set -euo pipefail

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


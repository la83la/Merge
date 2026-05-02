#!/usr/bin/env bash
set -euo pipefail

for method in bm25 rm3 q2d q2d_prf rar mmlf exp4fuse; do
  python -m qe_lab.run_openqa \
    --method "${method}" \
    --qa_file data/nq-test.csv \
    --ctx_file data/psgs_w100.tsv \
    --index_name wikipedia-dpr \
    --output_dir "outputs/nq/${method}" \
    --llm_provider openai \
    --llm_model gpt-4o \
    --n_docs 100 \
    --prf_docs 3 \
    --num_expansions 3 \
    --ks 5,20,100
done


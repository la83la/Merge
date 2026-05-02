#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-data}"
DPR_DIR="${2:-external/DPR}"

mkdir -p "${ROOT_DIR}/wiki" "${ROOT_DIR}/dpr" "$(dirname "${DPR_DIR}")"

if [ ! -d "${DPR_DIR}/.git" ]; then
  git clone https://github.com/facebookresearch/DPR.git "${DPR_DIR}"
fi

if [ ! -f "${ROOT_DIR}/wiki/psgs_w100.tsv" ]; then
  if [ ! -f "${ROOT_DIR}/wiki/psgs_w100.tsv.gz" ]; then
    wget -O "${ROOT_DIR}/wiki/psgs_w100.tsv.gz" \
      https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz
  fi
  gunzip -k "${ROOT_DIR}/wiki/psgs_w100.tsv.gz"
fi

python "${DPR_DIR}/dpr/data/download_data.py" \
  --resource data.retriever.qas.nq \
  --output_dir "${ROOT_DIR}/dpr"

python "${DPR_DIR}/dpr/data/download_data.py" \
  --resource data.retriever.qas.trivia \
  --output_dir "${ROOT_DIR}/dpr"

python "${DPR_DIR}/dpr/data/download_data.py" \
  --resource data.retriever.qas.webq \
  --output_dir "${ROOT_DIR}/dpr"

python scripts/convert_dpr_qas.py \
  --input_root "${ROOT_DIR}/dpr" \
  --output_dir "${ROOT_DIR}/openqa"

echo "Done. OpenQA files:"
find "${ROOT_DIR}/openqa" -type f -maxdepth 1 | sort


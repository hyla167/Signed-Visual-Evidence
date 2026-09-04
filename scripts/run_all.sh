#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODELS="${MODELS:-qwen2.5-vl-7b internvl3-8b}"
DATASETS="${DATASETS:-pope cvbench vilp mmvet}"
STAGES="${STAGES:-generate score label}"

for model in $MODELS; do
  for dataset in $DATASETS; do
    for stage in $STAGES; do
      echo "=== $stage $dataset $model ==="
      python -m prism.cli "$stage" --config "configs/${dataset}.yaml" \
        --set "model.name=${model}" || break
    done
  done
done

python main_table.py --models $MODELS

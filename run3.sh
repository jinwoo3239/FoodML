#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

DATASET="${1:-all}"

case "$DATASET" in

    all|ODT|MultiTaste|Sweet)
        ;;

    *)
        echo "Usage: bash run3.sh DATASET [--check-only] [--smoke-test] [--force]"
        exit 1
        ;;

esac

if [[ $# -gt 0 ]]; then
    shift
fi

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "Stage 3: Training data size evaluation"
echo "Dataset: $DATASET"
echo "Environment: food_ml"
echo "========================================"

conda run --no-capture-output -n food_ml \
    python -m src.data_size \
    --dataset "$DATASET" \
    "$@"

echo "========================================"
echo "Stage 3 execution completed"
echo "========================================"

#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

DATASET="${1:-}"

case "$DATASET" in
    ODT|MultiTaste|Sweet|all)
        ;;
    *)
        echo "Usage: bash run.sh DATASET [--model MODEL] [--smoke-test] [--force]"
        exit 1
        ;;
esac

shift

SELECTED_MODEL=""
SMOKE_TEST=false
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do

    case "$1" in

        --model)
            SELECTED_MODEL="$2"
            shift 2
            ;;

        --force)
            EXTRA_ARGS+=(--force)
            shift
            ;;

        --smoke-test)
            SMOKE_TEST=true
            EXTRA_ARGS+=(--smoke-test)
            shift
            ;;

        *)
            echo "Unknown argument: $1"
            exit 1
            ;;

    esac

done

MODELS=(
    chemberta_mlm
    chemberta_mtr
    molformer
    unimol
    tabpfn
    tabpfn_ft
)

case "$SELECTED_MODEL" in
    ""|chemberta_mlm|chemberta_mtr|molformer|unimol|tabpfn|tabpfn_ft)
        ;;
    *)
        echo "Unknown model: $SELECTED_MODEL"
        exit 1
        ;;
esac

if [[ "$DATASET" == "all" ]]; then
    DATASETS=(ODT MultiTaste Sweet)
else
    DATASETS=("$DATASET")
fi

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false

PASSED=()
FAILED=()

for DATA in "${DATASETS[@]}"; do

    for MODEL in "${MODELS[@]}"; do

        if [[ -n "$SELECTED_MODEL" && "$MODEL" != "$SELECTED_MODEL" ]]; then
            continue
        fi

        case "$MODEL" in

            chemberta_mlm|chemberta_mtr)
                ENV=food_chemberta
                ;;

            molformer)
                ENV=food_molformer
                ;;

            unimol)
                ENV=food_unimol
                ;;

            tabpfn|tabpfn_ft)
                ENV=food_tabpfn
                ;;

        esac

        echo "========================================"
        echo "Dataset: $DATA"
        echo "Model: $MODEL"
        echo "Environment: $ENV"
        echo "Smoke test: $SMOKE_TEST"
        echo "========================================"

        if conda run --no-capture-output -n "$ENV" \
            python train.py \
            --dataset "$DATA" \
            --model "$MODEL" \
            "${EXTRA_ARGS[@]}"; then

            PASSED+=("$DATA / $MODEL")

        else

            FAILED+=("$DATA / $MODEL")

            if [[ "$SMOKE_TEST" == false ]]; then
                exit 1
            fi

        fi

    done

done

echo "========================================"
echo "Execution Summary"
echo "========================================"

echo "PASSED: ${#PASSED[@]}"

for ITEM in "${PASSED[@]}"; do
    echo "  [PASS] $ITEM"
done

echo "FAILED: ${#FAILED[@]}"

for ITEM in "${FAILED[@]}"; do
    echo "  [FAIL] $ITEM"
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
    exit 1
fi

#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

DATASET="${1:-all}"

case "$DATASET" in
    MultiTaste|Sweet|all)
        ;;
    *)
        echo "Usage: bash run2.sh DATASET [--model MODEL] [--descriptor DESCRIPTOR] [--smoke-test] [--force]"
        exit 1
        ;;
esac

if [[ $# -gt 0 ]]; then
    shift
fi

SELECTED_MODEL=""
SELECTED_DESCRIPTOR=""
EXTRA_ARGS=()
SMOKE_TEST=false

while [[ $# -gt 0 ]]; do

    case "$1" in

        --model)
            SELECTED_MODEL="$2"
            shift 2
            ;;

        --descriptor)
            SELECTED_DESCRIPTOR="$2"
            shift 2
            ;;

        --smoke-test)
            SMOKE_TEST=true
            EXTRA_ARGS+=(--smoke-test)
            shift
            ;;

        --force)
            EXTRA_ARGS+=(--force)
            shift
            ;;

        *)
            echo "Unknown argument: $1"
            exit 1
            ;;

    esac

done

case "$SELECTED_MODEL" in
    ""|tabpfn|tabpfn_ft)
        ;;
    *)
        echo "Unknown model: $SELECTED_MODEL"
        exit 1
        ;;
esac

if [[ "$DATASET" == "all" ]]; then
    DATASETS=(MultiTaste Sweet)
else
    DATASETS=("$DATASET")
fi

MODELS=(tabpfn tabpfn_ft)

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42

PASSED=()
FAILED=()
MATCHED=0

for DATA in "${DATASETS[@]}"; do

    case "$DATA" in

        MultiTaste)
            DESCRIPTORS=(virtuous mrmr)
            ;;

        Sweet)
            DESCRIPTORS=(dragon_3d dragon_md chemopy)
            ;;

    esac

    for DESC in "${DESCRIPTORS[@]}"; do

        if [[ -n "$SELECTED_DESCRIPTOR" && "$DESC" != "$SELECTED_DESCRIPTOR" ]]; then
            continue
        fi

        for MODEL in "${MODELS[@]}"; do

            if [[ -n "$SELECTED_MODEL" && "$MODEL" != "$SELECTED_MODEL" ]]; then
                continue
            fi

            MATCHED=$((MATCHED + 1))

            echo "========================================"
            echo "Dataset: $DATA"
            echo "Descriptor: $DESC"
            echo "Model: $MODEL"
            echo "Environment: food_tabpfn"
            echo "Smoke test: $SMOKE_TEST"
            echo "========================================"

            if conda run --no-capture-output -n food_tabpfn \
                python train.py \
                --dataset "$DATA" \
                --model "$MODEL" \
                --descriptor "$DESC" \
                "${EXTRA_ARGS[@]}"; then

                PASSED+=("$DATA / $DESC / $MODEL")

            else

                FAILED+=("$DATA / $DESC / $MODEL")

                if [[ "$SMOKE_TEST" == false ]]; then
                    exit 1
                fi

            fi

        done

    done

done

if [[ "$MATCHED" -eq 0 ]]; then
    echo "No matching dataset/descriptor/model"
    exit 1
fi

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

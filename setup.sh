#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

ENVS=(
    food_chemberta
    food_molformer
    food_unimol
    food_tabpfn
)

for ENV in "${ENVS[@]}"; do

    if [[ $# -gt 0 && "$1" != "$ENV" ]]; then
        continue
    fi

    echo "========================================"
    echo "Setting up $ENV"
    echo "========================================"

    if conda run -n "$ENV" python --version >/dev/null 2>&1; then
        echo "Using existing environment: $ENV"
    else
        conda create -n "$ENV" python=3.10 -y
    fi

    conda run --no-capture-output -n "$ENV" \
        python -m pip install torch==2.7.1 \
        --index-url "$TORCH_INDEX"

    conda run --no-capture-output -n "$ENV" \
        python -m pip install \
        -r "environments/${ENV}.txt"

    conda run --no-capture-output -n "$ENV" \
        python -m pip check

    conda run --no-capture-output -n "$ENV" \
        python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

    conda env export -n "$ENV" --no-builds \
        > "environments/${ENV}.yml"

done

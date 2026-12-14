# FoodML

Data-Efficient Prediction of Food-Related Molecular Properties Using Tabular Foundation Models

## Overview

This repository provides the datasets, source code, and computational workflows
for evaluating the predictive performance and data efficiency of foundation
models in food-related molecular property prediction.

## Datasets

| Dataset | Prediction target | Task | Train | Test |
|---|---|---|---:|---:|
| ODT | Odor detection threshold | Regression | 801 | 201 |
| MultiTaste | Taste class | Multiclass classification | 1,307 | 3,410 |
| Sweet | Sweetness | Binary classification | 2,205 | 161 |

The original training and test splits were retained for comparative evaluation.
Sample availability may vary depending on the molecular descriptor set.

## Experimental Workflow

1. Reproduction of top-performing models from previous studies and comparison with TabPFN.
2. Evaluation of pre-trained and fine-tuned foundation models.
3. Evaluation of predictive performance across different training data sizes.

## Foundation Models

- ChemBERTa-MLM
- ChemBERTa-MTR
- MoLFormer
- TabPFN
- TabPFN-FT

## Repository Structure

```text
FoodML/
├── datasets/
├── environments/
├── Figures/
├── src/
├── 01_ODT.ipynb
├── 02_MultiTaste.ipynb
├── 03_Sweet.ipynb
├── config.yaml
├── train.py
├── setup.sh
├── run.sh
├── run2.sh
├── run3.sh
└── README.md
```

## Environment Setup

```bash
bash setup.sh
```

## Reproduction

The original models can be reproduced using the following notebooks:

- 01_ODT.ipynb
- 02_MultiTaste.ipynb
- 03_Sweet.ipynb

The experimental workflows can be executed using the provided Bash scripts.

```bash
bash run.sh
bash run2.sh
bash run3.sh
```

## Citation

Citation information will be provided upon publication.

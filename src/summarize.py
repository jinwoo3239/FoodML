from pathlib import Path

import numpy as np
import pandas as pd

from src.ft_metrics import evaluate


ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    "chemberta_mlm",
    "chemberta_mtr",
    "molformer",
    "unimol",
    "tabpfn",
    "tabpfn_ft"
]

TASKS = {
    "ODT": "regression",
    "MultiTaste": "multiclass",
    "Sweet": "binary"
}


def summarize(dataset):

    result_dir = ROOT / "results" / dataset

    rows = []
    predictions = {}

    for name in MODELS:

        path = result_dir / name

        if not (path / "metrics.csv").exists():
            continue

        metrics = pd.read_csv(path / "metrics.csv")

        rows.append(
            metrics.loc[metrics["Split"] == "test"]
        )

        table = pd.read_csv(path / "predictions.csv")

        predictions[name] = table.loc[
            table["Split"] == "test"
        ].copy()

    if not rows:
        return

    summary = pd.concat(rows, ignore_index=True)

    summary.to_csv(
        result_dir / "foundation_summary.csv",
        index=False
    )

    common_ids = set.intersection(*[
        set(table["ID"])
        for table in predictions.values()
    ])

    matched_rows = []

    for name, table in predictions.items():

        table = table.loc[
            table["ID"].isin(common_ids)
        ].copy()

        probability_columns = sorted(
            [
                col for col in table.columns
                if col.startswith("Probability_")
            ],
            key=lambda col: int(col.split("_")[-1])
        )

        prob = (
            table[probability_columns].to_numpy()
            if probability_columns
            else None
        )

        scores = evaluate(
            table["Actual"].to_numpy(),
            table["Predicted"].to_numpy(),
            TASKS[dataset],
            prob
        )

        matched_rows.append({
            "Dataset": dataset,
            "Model": name,
            "N_Test": len(table),
            **scores
        })

    matched = pd.DataFrame(matched_rows)

    matched.to_csv(
        result_dir / "foundation_matched_summary.csv",
        index=False
    )

    print(f"\n{dataset}")
    print(matched.round(4).to_string(index=False))


if __name__ == "__main__":

    for dataset in TASKS:
        summarize(dataset)
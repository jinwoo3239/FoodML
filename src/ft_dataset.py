from pathlib import Path

import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_dataset(dataset, input_type="smiles", descriptor=None):

    data_dir = ROOT / "datasets" / dataset

    if input_type == "smiles":
        path = data_dir / "smiles"

    elif input_type == "descriptor":
        path = data_dir / "descriptors"

        if descriptor is not None:
            path = path / descriptor

    else:
        raise ValueError(input_type)

    train = pd.read_csv(path / "train.csv")
    test = pd.read_csv(path / "test.csv")

    split = pd.read_csv(data_dir / "split.csv")

    config = json.loads(
        (data_dir / "config.json").read_text(encoding="utf-8")
    )

    train = train.merge(
        split[["ID", "ft_split"]],
        on="ID",
        how="left",
        validate="one_to_one"
    )

    train_set = train.loc[
        train["ft_split"] == "train"
    ].drop(columns="ft_split").reset_index(drop=True)

    val_set = train.loc[
        train["ft_split"] == "val"
    ].drop(columns="ft_split").reset_index(drop=True)

    test_set = test.reset_index(drop=True)

    return train_set, val_set, test_set, config
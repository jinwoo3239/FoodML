import pandas as pd


def prepare_descriptor(df, smiles, features):

    desc = df[["can-smiles", "taste"] + features].copy()

    desc = desc.rename(columns={
        "can-smiles": "SMILES",
        "taste": "Target"
    })

    desc["Target"] = desc["Target"].astype(int)

    table = smiles[["ID", "SMILES", "Target"]].merge(
        desc,
        on=["SMILES", "Target"],
        how="inner",
        validate="one_to_one"
    )

    return table[["ID", "Target"] + features]


def load_boruta(path):

    table = pd.read_csv(path, sep="\t", header=None)

    features = table.loc[
        table[1].astype(str).str.strip().eq("Confirmed"),
        0
    ]

    return features.astype(str).str.strip("`").tolist()
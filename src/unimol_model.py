import hashlib
import pickle

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from unimol_tools.models.unimolv2 import UniMolV2Model
from unimol_tools.data.conformer import UniMolV2Feature

from src.heads import PredictionHead


class UniMolDataset(Dataset):

    def __init__(self, features, targets):

        self.features = features
        self.targets = targets

    def __len__(self):

        return len(self.targets)

    def __getitem__(self, index):

        return self.features[index], self.targets[index]


class UniMolModel(nn.Module):

    def __init__(self, output_dim, hidden_dims, dropout):

        super().__init__()

        self.encoder = UniMolV2Model(
            output_dim=1,
            model_size="84m"
        )

        self.head = PredictionHead(
            input_dim=self.encoder.args.encoder_embed_dim,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            dropout=dropout
        )

    def forward(self, inputs):

        outputs = self.encoder(
            **inputs,
            return_repr=True
        )

        embedding = (
            outputs["cls_repr"]
            if isinstance(outputs, dict)
            else outputs
        )

        return self.head(embedding)


def prepare_unimol(train, val, test, config, dataset, root):

    seed = config["seed"]
    settings = config["datasets"][dataset]
    task = settings["task"]

    cache_dir = root / "cache" / "unimol"
    cache_dir.mkdir(parents=True, exist_ok=True)

    generator = UniMolV2Feature(
        seed=seed,
        max_atoms=128,
        remove_hs=True,
        multi_process=False
    )

    datasets = []
    valid_frames = []

    for split, frame in [
        ("train", train),
        ("val", val),
        ("test", test)
    ]:

        frame = frame.reset_index(drop=True)

        signature = hashlib.sha256(
            frame[["ID", "SMILES"]].to_csv(index=False).encode()
            + str(seed).encode()
        ).hexdigest()[:16]

        cache_file = (
            cache_dir / f"{dataset}_{split}_{signature}.pkl"
        )

        failed_file = (
            cache_dir / f"{dataset}_{split}_failed.csv"
        )

        if cache_file.exists():

            with cache_file.open("rb") as f:
                cached = pickle.load(f)

            if isinstance(cached, dict):

                features = cached["features"]
                valid_indices = cached["valid_indices"]
                failed = cached["failed"]

            else:

                features = cached
                valid_indices = list(range(len(frame)))
                failed = []

            print(f"{dataset} / {split}: Using cached conformers")

        else:

            features = []
            valid_indices = []
            failed = []

            for i, row in tqdm(
                frame.iterrows(),
                total=len(frame),
                desc=f"{dataset} / {split} conformers"
            ):

                try:

                    feature, mol = generator.single_process(
                        row["SMILES"]
                    )

                    features.append(feature)
                    valid_indices.append(i)

                except Exception as e:

                    failed.append({
                        "Index": i,
                        "ID": row["ID"],
                        "SMILES": row["SMILES"],
                        "Target": row["Target"],
                        "Error": str(e)
                    })

            with cache_file.open("wb") as f:

                pickle.dump({
                    "features": features,
                    "valid_indices": valid_indices,
                    "failed": failed
                }, f)

        valid_frame = frame.iloc[
            valid_indices
        ].reset_index(drop=True)

        if len(features) != len(valid_frame):

            raise ValueError(
                "Uni-Mol feature and sample count mismatch."
            )

        if len(valid_frame) == 0:

            raise ValueError(
                f"No valid molecules: {dataset} / {split}"
            )

        pd.DataFrame(
            failed,
            columns=[
                "Index",
                "ID",
                "SMILES",
                "Target",
                "Error"
            ]
        ).to_csv(
            failed_file,
            index=False
        )

        print(
            f"{dataset} / {split}: "
            f"{len(valid_frame)}/{len(frame)} valid, "
            f"{len(failed)} failed"
        )

        datasets.append(
            UniMolDataset(
                features,
                valid_frame["Target"].tolist()
            )
        )

        valid_frames.append(valid_frame)

    class CollatorContext:
        padding_idx = 0

    context = CollatorContext()

    def collator(batch):

        inputs, targets = UniMolV2Model.batch_collate_fn(
            context, batch
        )

        dtype = (
            torch.float32
            if task == "regression"
            else torch.long
        )

        targets = torch.as_tensor(
            targets, dtype=dtype
        ).reshape(-1)

        return inputs, targets

    def build_model(trial):

        return UniMolModel(
            output_dim=settings["num_classes"],
            hidden_dims=trial["hidden_dims"],
            dropout=trial["dropout"]
        )

    return datasets, collator, build_model, valid_frames
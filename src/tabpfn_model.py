import gc
import json
import logging
import os
import re
import shutil

from itertools import product
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

from src.seed import set_seed
from src.ft_dataset import load_dataset
from src.ft_metrics import evaluate


class EpochHistory(logging.Handler):

    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):

        message = record.getMessage()

        epoch = re.search(r"Epoch\s+(\d+)\s+Evaluation", message)
        score = re.search(r"Val\s+([^:]+):\s*([-+\d.eE]+)", message)
        loss = re.search(r"Train Loss:\s*([-+\d.eE]+)", message)

        if epoch and score:

            self.rows.append({
                "Epoch": int(epoch.group(1)),
                "Val_Metric": score.group(1),
                "Val_Score": float(score.group(2)),
                "Train_Loss": float(loss.group(1)) if loss else np.nan
            })


# DESCRIPTOR_EXTENSION_V2
def prepare_selected_tabular(dataset, descriptor, root):

    data_dir = root / "datasets" / dataset

    if dataset == "MultiTaste":

        if descriptor == "virtuous":

            path = data_dir / "selected_descriptors"

            features = None

        elif descriptor == "mrmr":

            path = data_dir / "benchmark_descriptors"

            # Reuse the exact features of the original TabPFN benchmark
            candidates = list(
                root.rglob("TabPFN_mRMR_parameters.json")
            )

            if not candidates:
                raise FileNotFoundError(
                    "TabPFN_mRMR_parameters.json not found"
                )

            feature_lists = [
                json.loads(
                    p.read_text(encoding="utf-8")
                )["features"]
                for p in candidates
            ]

            features = feature_lists[0]

            if any(f != features for f in feature_lists):
                raise ValueError(
                    "Conflicting saved mRMR feature lists"
                )

        else:
            raise ValueError(descriptor)

    elif dataset == "Sweet":

        if descriptor not in [
            "dragon_3d",
            "dragon_md",
            "chemopy"
        ]:
            raise ValueError(descriptor)

        path = (
            data_dir
            / "benchmark_descriptors"
            / descriptor
        )

        features = json.loads(
            (path / "features.json").read_text(
                encoding="utf-8"
            )
        )

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    # Load existing benchmark descriptors
    original_train = pd.read_csv(path / "train.csv")
    test = pd.read_csv(path / "test.csv")

    if features is None:
        features = original_train.drop(
            columns=["ID", "Target"]
        ).columns.tolist()

    if len(features) != len(set(features)):
        raise ValueError("Duplicate features")

    for frame in [original_train, test]:

        if not frame["ID"].is_unique:
            raise ValueError("Duplicate sample IDs")

        missing = set(features) - set(frame.columns)

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

    # Preserve the original FT split
    split = pd.read_csv(data_dir / "split.csv")

    if not split["ID"].is_unique:
        raise ValueError("Duplicate split IDs")

    train_ids = set(
        split.loc[
            split["ft_split"] == "train", "ID"
        ]
    )

    val_ids = set(
        split.loc[
            split["ft_split"] == "val", "ID"
        ]
    )

    test_ids = set(
        split.loc[
            split["ft_split"] == "test", "ID"
        ]
    )

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert set(original_train["ID"]).issubset(
        train_ids | val_ids
    )

    assert set(test["ID"]).issubset(test_ids)

    train = original_train.loc[
        original_train["ID"].isin(train_ids)
    ].reset_index(drop=True)

    val = original_train.loc[
        original_train["ID"].isin(val_ids)
    ].reset_index(drop=True)

    test = test.reset_index(drop=True)

    assert len(train) + len(val) == len(original_train)

    # Verify target consistency against SMILES datasets
    reference = pd.concat([
        pd.read_csv(data_dir / "smiles" / "train.csv"),
        pd.read_csv(data_dir / "smiles" / "test.csv")
    ]).set_index("ID")["Target"]

    for frame in [train, val, test]:

        assert len(frame) > 0

        assert np.array_equal(
            frame["Target"].to_numpy(),
            reference.loc[frame["ID"]].to_numpy()
        )

    # Preserve the exact selected feature set
    def get_X(frame):

        return (
            frame[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    X_train = get_X(train)
    X_val = get_X(val)
    X_test = get_X(test)

    # Only impute when necessary.
    # Do not perform additional feature selection.
    if (
        X_train.isna().any().any()
        or X_val.isna().any().any()
        or X_test.isna().any().any()
    ):

        if X_train.isna().all().any():
            raise ValueError(
                "Selected feature is entirely missing in FT train"
            )

        imputer = SimpleImputer(strategy="median")

        X_train = imputer.fit_transform(X_train)
        X_val = imputer.transform(X_val)
        X_test = imputer.transform(X_test)

    else:

        X_train = X_train.to_numpy()
        X_val = X_val.to_numpy()
        X_test = X_test.to_numpy()

    assert X_train.shape[1] == len(features)
    assert X_val.shape[1] == len(features)
    assert X_test.shape[1] == len(features)

    print("=" * 60)
    print(f"Dataset: {dataset}")
    print(f"Descriptor: {descriptor}")
    print(f"Features: {len(features)}")
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")
    print("=" * 60)

    return (
        (train, val, test),
        (X_train, X_val, X_test),
        features
    )


def prepare_tabular(dataset, root):

    descriptor = "dragon_3d" if dataset == "Sweet" else None

    train, val, test, _ = load_dataset(
        dataset,
        input_type="descriptor",
        descriptor=descriptor
    )

    X_train = train.drop(columns=["ID", "Target"])
    X_val = val.drop(columns=["ID", "Target"])
    X_test = test.drop(columns=["ID", "Target"])

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    features = X_train.columns[
        X_train.isna().mean() <= 0.3
    ].tolist()

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train[features])
    X_val = imputer.transform(X_val[features])
    X_test = imputer.transform(X_test[features])

    selector = VarianceThreshold(0.0)

    X_train = selector.fit_transform(X_train)
    X_val = selector.transform(X_val)
    X_test = selector.transform(X_test)

    features = np.asarray(features)[
        selector.get_support()
    ].tolist()

    return (
        (train, val, test),
        (X_train, X_val, X_test),
        features
    )


def predict_scores(model, X, y, task):

    if task == "regression":

        pred = model.predict(X)
        prob = None

    else:

        prob = model.predict_proba(X)
        pred = prob.argmax(axis=1)

    scores = evaluate(y, pred, task, prob)

    return scores, pred, prob


def run_tabpfn(
    dataset, name, config, root,
    force=False, descriptor=None
):

    settings = config["datasets"][dataset]

    seed = config["seed"]
    task = settings["task"]
    selection_metric = settings["selection_metric"]

    result_name = (
        f"{name}_{descriptor}"
        if descriptor is not None
        else name
    )

    result_dir = (
        root
        / config.get("result_root", "results")
        / dataset
        / result_name
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    result_file = result_dir / "metrics.csv"

    if result_file.exists() and not force:
        print(f"{dataset} / {name}: Completed")
        return

    cache_dir = root / "pretrained" / "tabpfn"
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(cache_dir)

    from tabpfn import TabPFNClassifier, TabPFNRegressor

    from tabpfn.finetuning import (
        FinetunedTabPFNClassifier,
        FinetunedTabPFNRegressor
    )

    if descriptor is None:

        frames, arrays, features = prepare_tabular(
            dataset, root
        )

    else:

        frames, arrays, features = prepare_selected_tabular(
            dataset, descriptor, root
        )

    train, val, test = frames
    X_train, X_val, X_test = arrays

    y_train = train["Target"].to_numpy()
    y_val = val["Target"].to_numpy()
    y_test = test["Target"].to_numpy()

    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if name == "tabpfn_ft" and device != "cuda":
        raise RuntimeError("TabPFN fine-tuning requires CUDA in this setup.")

    model_class = (
        TabPFNRegressor
        if task == "regression"
        else TabPFNClassifier
    )

    ft_class = (
        FinetunedTabPFNRegressor
        if task == "regression"
        else FinetunedTabPFNClassifier
    )

    if name == "tabpfn":

        model = model_class(
            device=device,
            random_state=seed,
            n_estimators=8,
            ignore_pretraining_limits=True
        )

        model.fit(X_train, y_train)

        best_model = model

        best_config = {
            "seed": seed,
            "fine_tuning": False
        }

    else:

        ft_config = config["tabpfn_ft"]

        trials = list(product(
            ft_config["learning_rates"],
            ft_config["weight_decays"]
        ))

        minimize = task == "regression"

        best_score = np.inf if minimize else -np.inf

        best_model = None
        best_config = None

        search_results = []
        all_history = []

        logger = logging.getLogger("tabpfn.finetuning")
        logger.setLevel(logging.INFO)

        for trial_id, (lr, wd) in enumerate(
            tqdm(trials, desc=f"{dataset} / TabPFN-FT"),
            1
        ):

            set_seed(seed)

            trial_dir = result_dir / "temporary_trial"

            if trial_dir.exists():
                shutil.rmtree(trial_dir)

            trial_dir.mkdir()

            handler = EpochHistory()
            logger.addHandler(handler)

            model = ft_class(
                device=device,
                epochs=ft_config["max_epochs"],
                learning_rate=lr,
                weight_decay=wd,
                random_state=seed,
                early_stopping=True,
                early_stopping_patience=ft_config["patience"],
                n_finetune_ctx_plus_query_samples=512,
                n_estimators_finetune=2,
                n_estimators_validation=2,
                n_estimators_final_inference=8,
                use_activation_checkpointing=True,
                use_lr_scheduler=False,
                save_checkpoint_interval=None,
                eval_metric="mse" if task == "regression" else "log_loss"
            )

            try:

                model.fit(
                    X_train,
                    y_train,
                    X_val=X_val,
                    y_val=y_val,
                    output_dir=trial_dir
                )

            finally:

                logger.removeHandler(handler)

            scores, _, _ = predict_scores(
                model, X_val, y_val, task
            )

            score = float(scores[selection_metric])

            search_results.append({
                "Trial": trial_id,
                "Learning_Rate": lr,
                "Weight_Decay": wd,
                "Val_Score": score,
                **{f"Val_{k}": v for k, v in scores.items()}
            })

            history = pd.DataFrame(handler.rows)

            if not history.empty:

                history.insert(0, "Trial", trial_id)
                all_history.append(history)

            improved = (
                score < best_score
                if minimize
                else score > best_score
            )

            if improved:

                best_score = score
                best_model = model

                best_config = {
                    "trial": trial_id,
                    "learning_rate": lr,
                    "weight_decay": wd,
                    "best_score": score,
                    "seed": seed,
                    "fine_tuning": True,
                    "early_stopping_metric": (
                        "mse" if minimize else "log_loss"
                    ),
                    "selection_metric": selection_metric
                }

                best_dir = result_dir / "best_model"

                if best_dir.exists():
                    shutil.rmtree(best_dir)

                trial_dir.rename(best_dir)

                history.to_csv(
                    result_dir / "history.csv",
                    index=False
                )

                (result_dir / "best_config.json").write_text(
                    json.dumps(best_config, indent=2),
                    encoding="utf-8"
                )

            else:

                shutil.rmtree(trial_dir)

            pd.DataFrame(search_results).to_csv(
                result_dir / "search_results.csv",
                index=False
            )

            if all_history:

                pd.concat(
                    all_history,
                    ignore_index=True
                ).to_csv(
                    result_dir / "all_history.csv",
                    index=False
                )

            del model

            gc.collect()
            torch.cuda.empty_cache()

    metrics_rows = []
    predictions = []

    for split, frame, X, y in [
        ("validation", val, X_val, y_val),
        ("test", test, X_test, y_test)
    ]:

        scores, pred, prob = predict_scores(
            best_model, X, y, task
        )

        metrics_rows.append({
            "Dataset": dataset,
            "Model": result_name,
            "Descriptor": descriptor or "default",
            "Split": split,
            "N_Train": len(train),
            "N_Validation": len(val),
            "N_Test": len(test),
            "Features": len(features),
            **scores
        })

        table = pd.DataFrame({
            "ID": frame["ID"],
            "Split": split,
            "Actual": y,
            "Predicted": pred
        })

        if prob is not None:

            for i in range(prob.shape[1]):
                table[f"Probability_{i}"] = prob[:, i]

        predictions.append(table)

    best_config.update({
        "tabpfn_version": version("tabpfn"),
        "torch_version": torch.__version__,
        "features": features,
        "descriptor": descriptor or "default",
        "n_train": len(train),
        "n_validation": len(val),
        "n_test": len(test),
        "preprocessing": (
            "Existing benchmark features; train-only median imputation if needed"
            if descriptor is not None
            else "Train-only median imputation and variance filtering"
        )
    })

    (result_dir / "best_config.json").write_text(
        json.dumps(best_config, indent=2, default=str),
        encoding="utf-8"
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        result_dir / "predictions.csv",
        index=False
    )

    pd.DataFrame(metrics_rows).to_csv(
        result_file,
        index=False
    )

    print(pd.DataFrame(metrics_rows))

import argparse
import json
import random
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]

RATIOS = [20, 40, 60, 80, 100]
SEEDS = list(range(42, 52))

TASKS = {
    "ODT": "regression",
    "MultiTaste": "multiclass",
    "Sweet": "binary"
}

GROUPS = {
    "ODT": [
        (
            "molecular",
            "benchmark_descriptors",
            ["XGBoost", "GBDT", "LightGBM", "TabPFN"]
        )
    ],

    "MultiTaste": [
        (
            "virtuous",
            "selected_descriptors",
            ["VirtuousMultiTaste", "TabPFN_Virtuous"]
        ),
        (
            "mrmr",
            "benchmark_descriptors",
            ["XGBoost_mRMR", "RF_mRMR", "TabPFN_mRMR"]
        )
    ],

    "Sweet": [
        (
            "dragon_3d",
            "benchmark_descriptors/dragon_3d",
            ["AB_Boruta_Dragon3D", "TabPFN_Boruta_dragon_3d"]
        ),
        (
            "dragon_md",
            "benchmark_descriptors/dragon_md",
            ["AB_Boruta_Dragon2D", "TabPFN_Boruta_dragon_md"]
        ),
        (
            "chemopy",
            "benchmark_descriptors/chemopy",
            ["RF_Boruta_ChemoPy", "TabPFN_Boruta_chemopy"]
        )
    ]
}


# ============================================================
# 1. Utilities
# ============================================================

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".json.tmp")

    tmp.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

    tmp.replace(path)


def save_csv(path, df):

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".csv.tmp")

    df.to_csv(tmp, index=False)

    tmp.replace(path)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Load optimized benchmark parameters
# ============================================================

def parameter_path(dataset, model):

    folder = ROOT / "results" / dataset / "benchmark"

    path = folder / f"{model}_parameters.json"

    if path.exists():
        return path

    candidates = [
        p for p in folder.glob("*_parameters.json")
        if p.name.lower() == path.name.lower()
    ]

    if len(candidates) != 1:

        raise FileNotFoundError(
            f"Benchmark parameters not found: {path}"
        )

    return candidates[0]


# ============================================================
# 3. Load benchmark datasets
# ============================================================

def load_group(dataset, group, relative_path, models):

    data_dir = ROOT / "datasets" / dataset
    folder = data_dir / relative_path

    train = pd.read_csv(
        folder / "train.csv"
    ).reset_index(drop=True)

    test = pd.read_csv(
        folder / "test.csv"
    ).reset_index(drop=True)

    configs = {
        model: read_json(parameter_path(dataset, model))
        for model in models
    }

    tabpfn_name = next(
        model for model in models
        if model.startswith("TabPFN")
    )

    if group == "mrmr":

        features = read_json(
            data_dir / "mrmr_features.json"
        )

        saved_features = configs[tabpfn_name].get("features")

        if saved_features != features:

            raise ValueError(
                "Saved TabPFN mRMR features differ "
                "from the common mRMR feature list."
            )

    else:

        features = [
            col for col in train.columns
            if col not in ["ID", "Target"]
        ]

        saved_features = configs[tabpfn_name].get("features")

        if saved_features is not None:

            if saved_features != features:

                raise ValueError(
                    f"Feature mismatch: {dataset}/{group}"
                )

    if dataset == "Sweet":

        expected_features = {
            "dragon_3d": 510,
            "dragon_md": 459,
            "chemopy": 355
        }

        assert len(features) == expected_features[group]

        assert read_json(
            folder / "features.json"
        ) == features

    if group == "virtuous":
        assert len(features) == 15

    assert len(features) == len(set(features))

    assert train["ID"].is_unique
    assert test["ID"].is_unique

    assert not train["ID"].isna().any()
    assert not test["ID"].isna().any()

    assert not train["Target"].isna().any()
    assert not test["Target"].isna().any()

    assert set(train["ID"]).isdisjoint(test["ID"])

    for frame in [train, test]:

        assert set(features).issubset(frame.columns)

        frame[features] = frame[features].apply(
            pd.to_numeric,
            errors="raise"
        )

        if not np.isfinite(
            frame[features].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite descriptors: {dataset}/{group}"
            )

    print(
        f"[CHECK] {dataset}/{group} | "
        f"Train={len(train)} | "
        f"Test={len(test)} | "
        f"Features={len(features)}"
    )

    return train, test, features, configs


# ============================================================
# 4. Stratified nested sampling
# ============================================================

def get_strata(y, task):

    if task == "regression":

        bins = pd.qcut(
            y,
            q=10,
            labels=False,
            duplicates="drop"
        )

        if bins.isna().all():
            return np.zeros(len(y), dtype=int)

        if bins.isna().any():
            raise ValueError("Invalid regression strata")

        return bins.to_numpy(dtype=int)

    return y.to_numpy(dtype=int)


def nested_order(strata, seed):

    rng = np.random.default_rng(seed)

    indices = []
    priorities = []

    for label in np.unique(strata):

        idx = np.where(strata == label)[0]
        idx = rng.permutation(idx)

        priority = (
            np.arange(len(idx)) + 0.5
        ) / len(idx)

        indices.extend(idx.tolist())
        priorities.extend(priority.tolist())

    indices = np.asarray(indices, dtype=int)
    priorities = np.asarray(priorities)

    order = np.lexsort(
        (
            rng.random(len(indices)),
            priorities
        )
    )

    return indices[order]


def prepare_subsets(train, task, ratios, seeds, out):

    strata = get_strata(train["Target"], task)

    subsets = {}
    sampling_ids = []
    sampling_summary = []
    target_summary = []

    for seed in seeds:

        order = nested_order(strata, seed)

        previous = set()

        for ratio in ratios:

            n = max(
                1,
                int(np.floor(len(train) * ratio / 100 + 0.5))
            )

            idx = np.sort(order[:n])

            assert previous.issubset(set(idx))

            previous = set(idx)

            assert set(strata[idx]) == set(strata)

            subsets[(seed, ratio)] = idx

            subset = train.iloc[idx][
                ["ID", "Target"]
            ].copy()

            subset["Seed"] = seed
            subset["Train_Ratio"] = ratio
            subset["Stratum"] = strata[idx]

            sampling_ids.append(subset)

            for label in np.unique(strata):

                count = int(
                    np.sum(strata[idx] == label)
                )

                sampling_summary.append({
                    "Seed": seed,
                    "Train_Ratio": ratio,
                    "N_Train": n,
                    "Stratum": int(label),
                    "Count": count,
                    "Proportion": count / n,
                    "Original_Proportion": float(
                        np.mean(strata == label)
                    )
                })

            if task == "regression":

                y = subset["Target"]

                target_summary.append({
                    "Seed": seed,
                    "Train_Ratio": ratio,
                    "N_Train": n,
                    "Mean": y.mean(),
                    "SD": y.std(),
                    "Min": y.min(),
                    "Q25": y.quantile(0.25),
                    "Median": y.median(),
                    "Q75": y.quantile(0.75),
                    "Max": y.max()
                })

    save_csv(
        out / "sampling_ids.csv",
        pd.concat(sampling_ids, ignore_index=True)
    )

    save_csv(
        out / "sampling_summary.csv",
        pd.DataFrame(sampling_summary)
    )

    if target_summary:

        save_csv(
            out / "target_distribution.csv",
            pd.DataFrame(target_summary)
        )

    return subsets


# ============================================================
# 5. Build optimized benchmark models
# ============================================================

def build_model(dataset, name, cfg, seed):

    from sklearn.ensemble import (
        GradientBoostingRegressor,
        RandomForestClassifier,
        AdaBoostClassifier
    )

    from sklearn.tree import DecisionTreeClassifier
    from sklearn.pipeline import Pipeline

    from sklearn.feature_selection import (
        SelectKBest,
        f_classif
    )

    from xgboost import XGBRegressor, XGBClassifier
    from lightgbm import LGBMRegressor

    if name.startswith("TabPFN"):

        from tabpfn import (
            TabPFNClassifier,
            TabPFNRegressor
        )

        saved_version = cfg.get("tabpfn_version")

        if saved_version:

            if saved_version != version("tabpfn"):

                raise RuntimeError(
                    f"TabPFN version mismatch: "
                    f"{saved_version} vs {version('tabpfn')}"
                )

        model = (
            TabPFNRegressor()
            if dataset == "ODT"
            else TabPFNClassifier()
        )

    elif name == "XGBoost":

        model = XGBRegressor(
            random_state=seed,
            n_jobs=1
        )

    elif name == "GBDT":

        model = GradientBoostingRegressor(
            random_state=seed
        )

    elif name == "LightGBM":

        model = LGBMRegressor(
            random_state=seed,
            n_jobs=1,
            verbosity=-1
        )

    elif name == "VirtuousMultiTaste":

        model = RandomForestClassifier(
            n_estimators=95,
            random_state=seed,
            n_jobs=1
        )

    elif name == "XGBoost_mRMR":

        model = Pipeline([
            (
                "selection",
                SelectKBest(f_classif)
            ),
            (
                "model",
                XGBClassifier(
                    random_state=seed,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    n_jobs=1
                )
            )
        ])

    elif name == "RF_mRMR":

        model = Pipeline([
            (
                "selection",
                SelectKBest(f_classif)
            ),
            (
                "model",
                RandomForestClassifier(
                    random_state=seed,
                    n_jobs=1
                )
            )
        ])

    elif name.startswith("AB_Boruta"):

        model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=1,
                random_state=seed
            ),
            random_state=seed
        )

    elif name == "RF_Boruta_ChemoPy":

        model = RandomForestClassifier(
            random_state=seed,
            n_jobs=1
        )

    else:

        raise ValueError(f"Unknown model: {name}")

    # Restore saved parameters and optimized parameters

    params = cfg.get(
        "parameters",
        cfg.get("full_params", {})
    )

    best_params = cfg.get("best_params", {})

    if not isinstance(params, dict):
        raise ValueError(f"Invalid parameters: {name}")

    if not isinstance(best_params, dict):
        raise ValueError(f"Invalid best parameters: {name}")

    if not params and not best_params:

        raise ValueError(
            f"Saved parameters not found: {name}"
        )

    valid = model.get_params(deep=True)

    structural = {
        "steps",
        "selection",
        "selection__score_func",
        "model",
        "estimator",
        "base_estimator"
    }

    restored = {}

    for key, value in {
        **params,
        **best_params
    }.items():

        if key in structural:

            if key in best_params:

                raise ValueError(
                    f"Cannot restore optimized object: {key}"
                )

            continue

        if key not in valid:

            if key in best_params:

                raise ValueError(
                    f"Unsupported optimized parameter: "
                    f"{name}/{key}"
                )

            continue

        if isinstance(value, str):

            if value.startswith(
                ("<function ", "<class ", "<bound method ")
            ):

                raise ValueError(
                    f"Cannot restore parameter: {name}/{key}"
                )

            if key.endswith("missing") and value.lower() == "nan":
                value = np.nan

        restored[key] = value

    model.set_params(**restored)

    # Vary only the experimental random seed

    seed_params = {
        key: seed
        for key in model.get_params(deep=True)
        if key == "random_state"
        or key.endswith("__random_state")
    }

    model.set_params(**seed_params)

    return model


# ============================================================
# 6. Individual experiment
# ============================================================

def run_experiment(
    dataset,
    group,
    name,
    cfg,
    train,
    test,
    features,
    indices,
    ratio,
    seed,
    out,
    force=False
):

    from src.ft_metrics import evaluate

    result_dir = (
        out
        / name
        / f"ratio_{ratio:03d}"
        / f"seed_{seed:03d}"
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_file = result_dir / "metrics.csv"

    subset = train.iloc[indices]

    experiment_config = {
        "Dataset": dataset,
        "Descriptor": group,
        "Model": name,
        "Train_Ratio": ratio,
        "Seed": seed,
        "Features": features,
        "Train_IDs": subset["ID"].tolist(),
        "Test_IDs": test["ID"].tolist(),
        "Benchmark_Config": cfg
    }

    # Resume completed experiments

    if (
        result_file.exists()
        and (result_dir / "predictions.csv").exists()
        and (result_dir / "config.json").exists()
        and not force
    ):

        old = read_json(
            result_dir / "config.json"
        )

        previous = {
            key: old.get(key)
            for key in experiment_config
        }

        if json.dumps(
            previous,
            sort_keys=True,
            default=str
        ) != json.dumps(
            experiment_config,
            sort_keys=True,
            default=str
        ):

            raise RuntimeError(
                f"Experiment settings changed: {result_dir}"
            )

        return (
            pd.read_csv(result_file).iloc[0].to_dict(),
            True
        )

    if result_file.exists():
        result_file.unlink()

    set_seed(seed)

    model = build_model(
        dataset,
        name,
        cfg,
        seed
    )

    X_train = subset[features].to_numpy()
    X_test = test[features].to_numpy()

    y_train = subset["Target"].to_numpy()
    y_test = test["Target"].to_numpy()

    task = TASKS[dataset]

    model.fit(X_train, y_train)

    if task == "regression":

        pred = model.predict(X_test)
        prob = None

    else:

        prob = model.predict_proba(X_test)

        classes = np.asarray(model.classes_)

        assert np.array_equal(
            classes,
            np.arange(len(classes))
        )

        pred = classes[prob.argmax(axis=1)]

    scores = evaluate(
        y_test,
        pred,
        task,
        prob
    )

    selected_features = features

    if name in ["XGBoost_mRMR", "RF_mRMR"]:

        mask = model.named_steps[
            "selection"
        ].get_support()

        selected_features = [
            feature
            for feature, keep in zip(features, mask)
            if keep
        ]

    row = {
        "Dataset": dataset,
        "Descriptor": group,
        "Model": name,
        "Split": "test",
        "Train_Ratio": ratio,
        "Seed": seed,
        "N_Train": len(subset),
        "N_Test": len(test),
        "Features": len(features),
        "Effective_Features": len(selected_features),
        **scores
    }

    predictions = pd.DataFrame({
        "ID": test["ID"],
        "Split": "test",
        "Actual": y_test,
        "Predicted": pred
    })

    if prob is not None:

        for i, c in enumerate(classes):

            predictions[f"Probability_{c}"] = prob[:, i]

    save_csv(
        result_dir / "predictions.csv",
        predictions
    )

    experiment_config.update({
        "Selected_Features": selected_features,
        "Parameters": model.get_params(deep=True)
    })

    save_json(
        result_dir / "config.json",
        experiment_config
    )

    # Save metrics last as completion marker

    save_csv(
        result_file,
        pd.DataFrame([row])
    )

    return row, False


# ============================================================
# 7. Summarize all repetitions
# ============================================================

def summarize(result_root):

    all_results = []

    for dataset in GROUPS:

        paths = sorted(
            (result_root / dataset).glob(
                "*/*/ratio_*/seed_*/metrics.csv"
            )
        )

        if not paths:
            continue

        df = pd.concat(
            [pd.read_csv(path) for path in paths],
            ignore_index=True
        )

        all_results.append(df)

        save_csv(
            result_root / dataset / "all_metrics.csv",
            df
        )

    if not all_results:
        return

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    results = results.sort_values([
        "Dataset",
        "Descriptor",
        "Model",
        "Train_Ratio",
        "Seed"
    ])

    save_csv(
        result_root / "all_metrics.csv",
        results
    )

    keys = [
        "Dataset",
        "Descriptor",
        "Model",
        "Train_Ratio"
    ]

    metrics = [
        col for col in [
            "R2", "R²", "MSE", "RMSE", "MAE",
            "Accuracy", "F1", "F2",
            "Precision", "Recall", "AUC",
            "AUROC", "AUPR", "NER",
            "Sensitivity", "Specificity"
        ]
        if col in results.columns
    ]

    summary = (
        results.groupby(keys)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(v) for v in col if v)
        if isinstance(col, tuple)
        else col
        for col in summary.columns
    ]

    counts = (
        results.groupby(keys)
        .size()
        .reset_index(name="N_Repeats")
    )

    summary = summary.merge(
        counts,
        on=keys
    )

    save_csv(
        result_root / "summary.csv",
        summary
    )

    for dataset in GROUPS:

        subset = summary.loc[
            summary["Dataset"] == dataset
        ]

        if not subset.empty:

            save_csv(
                result_root / dataset / "summary.csv",
                subset
            )


# ============================================================
# 8. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ODT", "MultiTaste", "Sweet", "all"]
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    args = parser.parse_args()

    datasets = (
        list(GROUPS)
        if args.dataset == "all"
        else [args.dataset]
    )

    ratios = [20] if args.smoke_test else RATIOS
    seeds = [42] if args.smoke_test else SEEDS

    if args.smoke_test:

        result_root = ROOT / "results" / "data_size_smoke"

    elif args.check_only:

        result_root = ROOT / "results" / "data_size_check"

    else:

        result_root = ROOT / "results" / "data_size"

    groups = []

    # Validate all datasets and parameters first

    for dataset in datasets:

        for group, relative_path, models in GROUPS[dataset]:

            train, test, features, configs = load_group(
                dataset,
                group,
                relative_path,
                models
            )

            for name in models:

                build_model(
                    dataset,
                    name,
                    configs[name],
                    42
                )

            out = result_root / dataset / group

            subsets = prepare_subsets(
                train,
                TASKS[dataset],
                ratios,
                seeds,
                out
            )

            groups.append((
                dataset,
                group,
                models,
                train,
                test,
                features,
                configs,
                subsets,
                out
            ))

    total = sum(
        len(item[2]) * len(ratios) * len(seeds)
        for item in groups
    )

    print("=" * 60)
    print(f"Total experiments: {total}")
    print("=" * 60)

    if args.check_only:

        print("[PASS] Dataset, sampling and parameter checks")

        return

    # Run all experiments

    with tqdm(
        total=total,
        desc="Stage 3",
        unit="fit",
        dynamic_ncols=True
    ) as progress:

        for (
            dataset,
            group,
            models,
            train,
            test,
            features,
            configs,
            subsets,
            out
        ) in groups:

            for seed in seeds:

                for ratio in ratios:

                    indices = subsets[(seed, ratio)]

                    for name in models:

                        progress.set_description(
                            f"{dataset}/{group}/{name}"
                        )

                        progress.set_postfix_str(
                            f"Train={ratio}% | Seed={seed}"
                        )

                        row, skipped = run_experiment(
                            dataset=dataset,
                            group=group,
                            name=name,
                            cfg=configs[name],
                            train=train,
                            test=test,
                            features=features,
                            indices=indices,
                            ratio=ratio,
                            seed=seed,
                            out=out,
                            force=args.force
                        )

                        primary_metric = {
                            "ODT": "RMSE",
                            "MultiTaste": "F1",
                            "Sweet": "AUROC"
                        }[dataset]

                        score = row.get(
                            primary_metric,
                            float("nan")
                        )

                        status = "SKIP" if skipped else "DONE"

                        tqdm.write(
                            f"[{status}] "
                            f"{dataset}/{group}/{name} | "
                            f"{ratio}% | "
                            f"Seed={seed} | "
                            f"{primary_metric}={score:.4f}"
                        )

                        progress.update(1)

                summarize(result_root)

    summarize(result_root)

    print("=" * 60)
    print("Stage 3 completed")
    print(f"Results: {result_root}")
    print("=" * 60)


if __name__ == "__main__":

    main()

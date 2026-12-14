
import argparse
import sys
import json

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import shap

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_size import (
    load_group,
    build_model,
    set_seed,
    save_csv,
    save_json
)


# ==================================================
# 1. Settings
# ==================================================

SEED = 42

N_BACKGROUND = 8
N_EXPLAIN = 32
N_PERMUTATIONS = 3

GROUPS = {

    "ODT": (
        "molecular",
        "benchmark_descriptors",
        ["LightGBM", "TabPFN"]
    ),

    "MultiTaste": (
        "mrmr",
        "benchmark_descriptors",
        ["RF_mRMR", "TabPFN_mRMR"]
    ),

    "Sweet": (
        "dragon_3d",
        "benchmark_descriptors/dragon_3d",
        [
            "AB_Boruta_Dragon3D",
            "TabPFN_Boruta_dragon_3d"
        ]
    )
}

DESCRIPTOR_NAMES = {
    "molecular": "Molecular (RDKit)",
    "mrmr": "Mordred (mRMR)",
    "dragon_3d": "Dragon (2D/3D)"
}


# ==================================================
# 2. SHAP analysis
# ==================================================

def run_importance(
    dataset,
    result_root,
    smoke_test=False,
    force=False
):

    group, relative_path, models = GROUPS[dataset]

    # Load existing benchmark datasets and parameters

    train, test, features, configs = load_group(
        dataset,
        group,
        relative_path,
        models
    )

    X_train = train[features].to_numpy(dtype=float)
    X_test = test[features].to_numpy(dtype=float)

    y_train = train["Target"].to_numpy()
    y_test = test["Target"].to_numpy()

    # Identical samples for both models

    rng = np.random.default_rng(SEED)

    n_background = min(
        2 if smoke_test else N_BACKGROUND,
        len(train)
    )

    n_explain = min(
        2 if smoke_test else N_EXPLAIN,
        len(test)
    )

    n_permutations = (
        1 if smoke_test else N_PERMUTATIONS
    )

    background_idx = np.sort(
        rng.choice(
            len(train),
            size=n_background,
            replace=False
        )
    )

    explain_idx = np.sort(
        rng.choice(
            len(test),
            size=n_explain,
            replace=False
        )
    )

    X_background = X_train[background_idx]
    X_explain = X_test[explain_idx]

    n_features = len(features)

    max_evals = (
        2 * n_features + 1
    ) * n_permutations

    output_dir = result_root / dataset

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {
        "Dataset": dataset,
        "Descriptor": DESCRIPTOR_NAMES[group],
        "Seed": SEED,
        "N_Train": len(train),
        "N_Test": len(test),
        "N_Features": n_features,
        "Features": features,
        "Background_IDs": (
            train.iloc[background_idx]["ID"].tolist()
        ),
        "Explain_IDs": (
            test.iloc[explain_idx]["ID"].tolist()
        ),
        "N_Background": n_background,
        "N_Explain": n_explain,
        "N_Permutations": n_permutations,
        "Max_Evals": max_evals,
        "Method": "Permutation SHAP",
        "SHAP_Version": version("shap"),
        "TabPFN_Version": version("tabpfn"),
        "Scikit_Learn_Version": version("scikit-learn"),
        "Benchmark_Configs": configs
    }

    config_path = output_dir / "config.json"

    if config_path.exists() and not force:

        old_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if old_config != json.loads(
            json.dumps(config, default=str)
        ):

            raise ValueError(
                f"Analysis settings changed: {dataset}. "
                "Use --force to rerun."
            )

    save_json(config_path, config)

    print("\n" + "=" * 70)
    print(f"Dataset: {dataset}")
    print(f"Descriptor: {DESCRIPTOR_NAMES[group]}")
    print(f"Train samples: {len(train)}")
    print(f"Test samples: {len(test)}")
    print(f"Features: {n_features}")
    print(f"Background samples: {n_background}")
    print(f"Explained samples: {n_explain}")
    print(f"Permutation cycles: {n_permutations}")
    print("=" * 70)

    for model_name in tqdm(
        models,
        desc=f"{dataset}: Models"
    ):

        model_dir = output_dir / model_name

        model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        importance_path = model_dir / "importance.csv"
        shap_path = model_dir / "shap_values.csv"

        # Resume completed analysis

        if (
            importance_path.exists()
            and shap_path.exists()
            and not force
        ):

            print(f"[SKIP] {dataset}/{model_name}")

            continue

        print(f"\n[FIT] {dataset}/{model_name}")

        set_seed(SEED)

        # Restore existing optimized parameters

        model = build_model(
            dataset,
            model_name,
            configs[model_name],
            SEED
        )

        # No grid search

        model.fit(
            X_train,
            y_train
        )


        # ==========================================
        # Prediction function
        # ==========================================

        if dataset == "ODT":

            predict_fn = model.predict

            output_names = ["pT"]

        else:

            predict_fn = model.predict_proba

            output_names = [
                str(c) for c in model.classes_
            ]


        # ==========================================
        # Reproduction check
        # ==========================================

        benchmark_dir = (
            ROOT / "results" / dataset / "benchmark"
        )

        saved = pd.read_csv(
            benchmark_dir
            / f"{model_name}_predictions.csv"
        )

        saved.columns = (
            saved.columns.str.strip().str.lower()
        )

        if "split" in saved.columns:

            saved = saved.loc[
                saved["split"]
                .astype(str)
                .str.lower()
                .eq("test")
            ]

        saved = saved.copy()
        saved["id"] = saved["id"].astype(str)

        if saved["id"].duplicated().any():

            raise ValueError(
                f"Duplicated prediction IDs: {model_name}"
            )

        saved = saved.set_index("id").loc[
            test["ID"].astype(str)
        ]

        if not np.allclose(
            saved["actual"].to_numpy(dtype=float),
            y_test.astype(float)
        ):

            raise ValueError(
                f"Target mismatch: {model_name}"
            )

        reproduced = model.predict(X_test)

        if dataset == "ODT":

            reference = saved["predicted"].to_numpy()

            difference = np.abs(
                reproduced - reference
            )

            reproduction = {
                "Mean_Absolute_Difference": (
                    float(difference.mean())
                ),
                "Max_Absolute_Difference": (
                    float(difference.max())
                ),
                "Matched": bool(
                    np.allclose(
                        reproduced,
                        reference,
                        atol=1e-4,
                        rtol=1e-4
                    )
                )
            }

        else:

            reference = saved["predicted"].to_numpy()

            probability_columns = [
                f"probability_{c}".lower()
                for c in model.classes_
            ]

            # Restore missing binary probability column

            if len(model.classes_) == 2:

                col_0, col_1 = probability_columns

                if col_0 not in saved.columns and col_1 in saved.columns:

                    saved[col_0] = 1.0 - saved[col_1]

                    print(
                        f"[INFO] Restored {col_0} from {col_1}"
                    )

                elif col_1 not in saved.columns and col_0 in saved.columns:

                    saved[col_1] = 1.0 - saved[col_0]

                    print(
                        f"[INFO] Restored {col_1} from {col_0}"
                    )

            reference_prob = saved[
                probability_columns
            ].to_numpy()

            reproduced_prob = model.predict_proba(
                X_test
            )

            probability_match = np.allclose(
                reproduced_prob,
                reference_prob,
                atol=1e-4,
                rtol=1e-4
            )

            reproduction = {
                "Prediction_Agreement": float(
                    np.mean(reproduced == reference)
                ),
                "Probability_Mean_Absolute_Difference":
                    float(np.abs(
                        reproduced_prob - reference_prob
                    ).mean()),
                "Matched": bool(
                    np.array_equal(reproduced, reference)
                    and probability_match
                )
            }

        save_json(
            model_dir / "reproduction.json",
            reproduction
        )

        print(
            f"[REPRODUCTION] {reproduction}"
        )

        if not reproduction["Matched"]:

            print(
                f"[WARNING] Benchmark predictions are not identical: "
                f"{dataset}/{model_name}. "
                "Continuing SHAP analysis using the restored model."
            )


        # ==========================================
        # Permutation SHAP
        # ==========================================

        print(f"[SHAP] {dataset}/{model_name}")

        masker = shap.maskers.Independent(
            X_background,
            max_samples=n_background
        )

        explainer = shap.PermutationExplainer(
            predict_fn,
            masker,
            feature_names=features,
            seed=SEED
        )

        shap_results = []

        for i in tqdm(
            range(n_explain),
            desc=f"{model_name}: SHAP samples",
            leave=False
        ):

            explanation = explainer(
                X_explain[i:i+1],
                max_evals=max_evals,
                silent=True
            )

            shap_results.append(
                np.asarray(explanation.values)
            )

        shap_values = np.concatenate(
            shap_results,
            axis=0
        )

        # Regression: sample × feature × 1
        # Classification: sample × feature × class

        if shap_values.ndim == 2:

            shap_values = shap_values[:, :, None]

        if shap_values.shape != (
            n_explain,
            n_features,
            len(output_names)
        ):

            raise ValueError(
                f"Unexpected SHAP shape: "
                f"{shap_values.shape}"
            )


        # ==========================================
        # Global feature importance
        # ==========================================

        mean_abs_shap = np.abs(
            shap_values
        ).mean(axis=(0, 2))

        total_importance = mean_abs_shap.sum()

        relative_importance = (
            mean_abs_shap / total_importance * 100
            if total_importance > 0
            else np.zeros_like(mean_abs_shap)
        )

        importance_df = pd.DataFrame({
            "Dataset": dataset,
            "Descriptor": DESCRIPTOR_NAMES[group],
            "Model": model_name,
            "Feature": features,
            "Mean_Abs_SHAP": mean_abs_shap,
            "Relative_Importance": relative_importance
        })

        importance_df = (
            importance_df
            .sort_values(
                "Mean_Abs_SHAP",
                ascending=False
            )
            .reset_index(drop=True)
        )

        importance_df["Rank"] = (
            importance_df.index + 1
        )


        # ==========================================
        # Individual SHAP values
        # ==========================================

        shap_frames = []

        for output_idx, output_name in enumerate(
            output_names
        ):

            frame = pd.DataFrame({
                "Dataset": dataset,
                "Descriptor": DESCRIPTOR_NAMES[group],
                "Model": model_name,
                "ID": np.repeat(
                    test.iloc[explain_idx]["ID"].to_numpy(),
                    n_features
                ),
                "Target": np.repeat(
                    y_test[explain_idx],
                    n_features
                ),
                "Output": output_name,
                "Feature": np.tile(
                    features,
                    n_explain
                ),
                "Feature_Value": X_explain.reshape(-1),
                "SHAP_Value": (
                    shap_values[:, :, output_idx]
                    .reshape(-1)
                )
            })

            shap_frames.append(frame)

        shap_df = pd.concat(
            shap_frames,
            ignore_index=True
        )

        save_csv(
            shap_path,
            shap_df
        )

        save_csv(
            importance_path,
            importance_df
        )

        print(
            f"[SAVED] {importance_path}"
        )


# ==================================================
# 3. Combine results
# ==================================================

def summarize(result_root):

    paths = sorted(
        result_root.glob("*/*/importance.csv")
    )

    if not paths:

        return

    results = pd.concat(
        [
            pd.read_csv(path)
            for path in paths
        ],
        ignore_index=True
    )

    save_csv(
        result_root / "all_importance.csv",
        results
    )


# ==================================================
# 4. Main
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=[
            "ODT",
            "MultiTaste",
            "Sweet",
            "all"
        ],
        default="all"
    )

    parser.add_argument(
        "--smoke-test",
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

    result_root = (
        ROOT
        / "results"
        / "importance"
        / (
            "smoke"
            if args.smoke_test
            else "main"
        )
    )

    for dataset in datasets:

        run_importance(
            dataset,
            result_root,
            smoke_test=args.smoke_test,
            force=args.force
        )

    summarize(result_root)

    print("\n[DONE] Feature importance analysis")


if __name__ == "__main__":

    main()

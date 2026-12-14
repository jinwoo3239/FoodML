import json
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, cross_val_score


def run_benchmark(
    models,
    train,
    test,
    cv,
    scoring,
    metrics,
    reference,
    result_dir,
    seed,
    force=False
):
    result_dir.mkdir(parents=True, exist_ok=True)

    X_train = train.drop(columns=["ID", "Target"]).to_numpy()
    X_test = test.drop(columns=["ID", "Target"]).to_numpy()

    y_train = train["Target"].to_numpy()
    y_test = test["Target"].to_numpy()

    results = []

    for name, (estimator, grid) in models.items():

        result_file = result_dir / f"{name}_metrics.json"

        if result_file.exists() and not force:
            saved = json.loads(result_file.read_text())
            results.append(saved["metrics"])
            print(f"{name}: Loaded saved results")
            continue

        trials = []
        best_score = -np.inf
        best_params = None

        for params in tqdm(ParameterGrid(grid), desc=name, unit="trial"):

            model = clone(estimator).set_params(**params)

            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score="raise"
            )

            score = float(scores.mean())

            trials.append({
                **params,
                "CV_mean": score,
                "CV_SD": float(scores.std(ddof=1))
            })

            if score > best_score:
                best_score = score
                best_params = params

        model = clone(estimator).set_params(**best_params)
        model.fit(X_train, y_train)

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        row = {
            "Model": name,
            "CV_R2" if scoring == "r2" else "CV_score": best_score,
            **{f"Train_{k}": v for k, v in metrics(y_train, pred_train).items()},
            **{f"Test_{k}": v for k, v in metrics(y_test, pred_test).items()}
        }

        row.update(reference.get(name, {}))

        pd.DataFrame(trials).to_csv(
            result_dir / f"{name}_search.csv", index=False
        )

        (result_dir / f"{name}_parameters.json").write_text(
            json.dumps({
                "best_params": best_params,
                "full_params": model.get_params(),
                "seed": seed
            }, indent=2, default=str),
            encoding="utf-8"
        )

        predictions = pd.concat([
            pd.DataFrame({
                "ID": train.ID,
                "Split": "train",
                "Actual": y_train,
                "Predicted": pred_train
            }),
            pd.DataFrame({
                "ID": test.ID,
                "Split": "test",
                "Actual": y_test,
                "Predicted": pred_test
            })
        ], ignore_index=True)

        if hasattr(model, "predict_proba"):
            probabilities = np.concatenate([
                model.predict_proba(X_train),
                model.predict_proba(X_test)
            ])

            for i, label in enumerate(model.classes_):
                predictions[f"Probability_{label}"] = probabilities[:, i]

        predictions.to_csv(
            result_dir / f"{name}_predictions.csv",
            index=False
        )

        result_file.write_text(
            json.dumps({"metrics": row}, indent=2),
            encoding="utf-8"
        )

        results.append(row)

        pd.DataFrame(results).to_csv(
            result_dir / "summary.csv",
            index=False
        )

        print(f"{name}: Best CV score = {best_score:.4f}")

    return results
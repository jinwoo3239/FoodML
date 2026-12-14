import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)


def evaluate(y, pred, task, prob=None):

    if task == "regression":

        mse = mean_squared_error(y, pred)

        return {
            "R2": r2_score(y, pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(y, pred)
        }

    if task == "binary":

        scores = {
            "Accuracy": accuracy_score(y, pred),
            "F1": f1_score(y, pred, zero_division=0),
            "NER": balanced_accuracy_score(y, pred),
            "Sensitivity": recall_score(
                y, pred, pos_label=1, zero_division=0
            ),
            "Specificity": recall_score(
                y, pred, pos_label=0, zero_division=0
            )
        }

        if prob is not None and len(np.unique(y)) == 2:

            scores.update({
                "AUROC": roc_auc_score(y, prob[:, 1]),
                "AUPR": average_precision_score(y, prob[:, 1])
            })

        return scores

    if task == "multiclass":

        scores = {
            "Accuracy": accuracy_score(y, pred),
            "F1": f1_score(
                y, pred, average="weighted", zero_division=0
            ),
            "F2": fbeta_score(
                y, pred, beta=2, average="weighted", zero_division=0
            ),
            "Precision": precision_score(
                y, pred, average="weighted", zero_division=0
            ),
            "Recall": recall_score(
                y, pred, average="weighted", zero_division=0
            )
        }

        if prob is not None and len(np.unique(y)) > 1:

            classes = np.unique(y)

            auc_scores = [
                roc_auc_score(
                    (y == c).astype(int), prob[:, int(c)]
                )
                for c in classes
            ]

            weights = [(y == c).sum() for c in classes]

            scores["AUC"] = np.average(
                auc_scores, weights=weights
            )

        return scores

    raise ValueError(task)
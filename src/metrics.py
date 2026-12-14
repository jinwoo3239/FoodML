from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    recall_score
)


def binary_metrics(y, p):
    return {
        "F1": f1_score(y, p, zero_division=0),
        "NER": balanced_accuracy_score(y, p),
        "Sensitivity": recall_score(y, p, pos_label=1, zero_division=0),
        "Specificity": recall_score(y, p, pos_label=0, zero_division=0)
    }


def binary_probability_metrics(y, prob):
    return {
        "AUROC": roc_auc_score(y, prob),
        "AUPR": average_precision_score(y, prob)
    }
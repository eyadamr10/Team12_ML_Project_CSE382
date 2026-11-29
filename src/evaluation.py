import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)

SCORING = {
    "regression": {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
    "classification": {
        "accuracy": "accuracy", "precision": "precision", "recall": "recall",
        "f1": "f1", "roc_auc": "roc_auc", "average_precision": "average_precision",
    },
}
SELECTION_METRIC = {"regression": "mae", "classification": "f1"}


def cv_metrics(scores, task, candidate=None):
    metrics = {}
    for name, scorer in SCORING[task].items():
        if candidate is None:
            values = scores[f"test_{name}"]
            mean, spread = values.mean(), values.std()
        else:
            mean = scores[f"mean_test_{name}"][candidate]
            spread = scores[f"std_test_{name}"][candidate]
        sign = -1 if scorer.startswith("neg_") else 1
        metrics[name] = {"mean": float(sign * mean), "std": float(spread)}
    return metrics


def test_metrics(model, x_test, y_test, task):
    predictions = model.predict(x_test)
    if task == "regression":
        return {
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": root_mean_squared_error(y_test, predictions),
            "r2": r2_score(y_test, predictions),
        }

    probability = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
        "average_precision": average_precision_score(y_test, probability),
        "confusion_matrix": np.asarray(confusion_matrix(y_test, predictions, labels=[0, 1])).tolist(),
    }

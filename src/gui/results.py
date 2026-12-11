import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

NAMES = {
    "adr": "ADR", "mae": "MAE", "rmse": "RMSE", "r2": "R²", "f1": "F1",
    "roc_auc": "ROC AUC", "pca": "PCA", "lda": "LDA", "gmm": "Gaussian mixture",
    "kmeans": "K-means", "davies_bouldin": "Davies–Bouldin", "iqr": "IQR",
    "svr": "RBF support vector regression",
}


def name_for(key):
    words = " ".join(NAMES.get(part, part) for part in key.split("_"))
    return NAMES.get(key, words[:1].upper() + words[1:])


def display(value):
    if isinstance(value, float):
        return f"{value:,.4f}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "—" if value is None or value == "" else str(value)


def label(text):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget

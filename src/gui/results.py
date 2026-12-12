import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHeaderView, QLabel, QSizePolicy, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from src.storage import read_json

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


class DataTable(QTableWidget):
    def __init__(self, headers=(), rows=()):
        super().__init__()
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.populate(headers, rows)

    def populate(self, headers, rows):
        self.clear()
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                self.setItem(i, j, QTableWidgetItem(display(value)))


class Figure(QLabel):
    def __init__(self, path):
        super().__init__()
        self.original = QPixmap(str(path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAccessibleName(path.stem.replace("_", " "))
        if self.original.isNull():
            self.setText("This figure is available after the analysis runs.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.original.isNull():
            self.setPixmap(self.original.scaled(
                event.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))


def csv_data(path):
    with path.open(encoding="utf-8", newline="") as source:
        headers, *rows = csv.reader(source)
    return [name_for(key) if key else "Field" for key in headers], rows


def csv_view(folder, choices):
    view = QWidget()
    layout = QVBoxLayout(view)
    choice = QComboBox()
    choice.setAccessibleName("Report table")
    for title, filename in choices:
        choice.addItem(title, filename)
    layout.addWidget(choice)
    table = DataTable()
    layout.addWidget(table)

    def update_table():
        table.populate(*csv_data(folder / choice.currentData()))

    choice.currentIndexChanged.connect(update_table)
    update_table()
    return view


def search_view(searches, metric=None):
    view = QWidget()
    layout = QVBoxLayout(view)
    choice = QComboBox()
    choice.setAccessibleName("Search model or algorithm")
    for key in searches:
        choice.addItem(name_for(key), key)
    summary = label("")
    table = DataTable()
    layout.addWidget(choice)
    layout.addWidget(summary)
    layout.addWidget(table)

    def update_trials():
        search = searches[choice.currentData()]
        space = search["space"]
        best = search["best_params"]
        summary.setText(
            f"Search space  {display(space)}\n"
            f"Best settings  {display({key: best[key] for key in space})}"
        )
        if metric:
            headers = ["Parameters", f"CV {name_for(metric)}", "CV SD", "Mean fold fit (s)"]
            rows = [
                (trial["params"], trial["cv"][metric]["mean"], trial["cv"][metric]["std"],
                 trial["mean_fold_fit_seconds"]) for trial in search["candidates"]
            ]
        else:
            headers = ["Parameters", "Silhouette", "Davies–Bouldin", "Smallest cluster", "Fit time (s)"]
            rows = [
                (trial["params"], trial["silhouette"], trial["davies_bouldin"],
                 f"{trial['smallest_scoring_cluster_share']:.1%}", trial["fit_seconds"])
                for trial in search["candidates"]
            ]
        table.populate(headers, rows)

    choice.currentIndexChanged.connect(update_trials)
    update_trials()
    return view


def model_comparisons(report):
    metric = report["selection_metric"]
    selected = report["selected"]
    scores = "  ·  ".join(f"{name_for(key)} {display(value)}" for key, value in selected["test"].items())
    text = (
        f"Selected by CV {name_for(metric)}  ·  {name_for(selected['model'])} "
        f"({selected['stage']}, {name_for(selected['representation']).lower()})\nHoldout  ·  {scores}"
    )
    fit_rows = report.get("development_refit_rows", report["development_rows"])
    if fit_rows < report["development_rows"]:
        text += f"\nFitting sample  ·  {fit_rows:,} bookings per fold and refit. Validation and holdout use all assigned rows."
    cv_keys = list(selected["cv"])
    test_keys = list(selected["test"])
    headers = ["Model", "Stage", "Features", *[f"CV {name_for(key)}" for key in cv_keys],
               *[f"Test {name_for(key)}" for key in test_keys], "Fit time (s)"]
    rows = [
        [name_for(row["model"]), row["stage"], name_for(row["representation"]),
         *[row["cv"][key]["mean"] for key in cv_keys], *[row["test"][key] for key in test_keys],
         row["development_fit_seconds"]]
        for row in report["runs"]
    ]
    overview = QWidget()
    layout = QVBoxLayout(overview)
    layout.addWidget(label(text))
    layout.addWidget(DataTable(headers, rows))
    return overview


class ReportTabs(QTabWidget):
    def refresh(self, folder, kind):
        title = self.tabText(self.currentIndex())
        while self.count():
            panel = self.widget(0)
            self.removeTab(0)
            panel.deleteLater()
        try:
            if kind == "dataset":
                self.show_dataset(folder)
            elif kind == "clustering":
                self.show_clusters(folder)
            else:
                self.show_models(folder)
        except FileNotFoundError:
            if not self.count():
                text = {
                    "dataset": "Run analysis to see the dataset summary, tables and distributions.",
                    "models": "Train this task to see the model comparison, tuning and holdout results.",
                    "clustering": "Run clustering to see the comparison, profiles and figures.",
                }[kind]
                self.addTab(label(text), "Results")
            else:
                self.addTab(label("Some results are missing. Run this analysis again to regenerate them."), "Missing results")
        except (OSError, ValueError, KeyError) as error:
            self.addTab(label(f"Could not read saved results. Run the analysis again.\n{error}"), "Results error")
        for index in range(self.count()):
            if self.tabText(index) == title:
                self.setCurrentIndex(index)
                break

    def show_dataset(self, folder):
        summary = read_json(folder / "summary.json")
        rows = [(name_for(key), value) for key, value in summary.items() if key not in {"missing", "cancellation_rate"}]
        rows.append(("Cancellation rate", f"{summary['cancellation_rate']:.1%}"))
        rows.extend((f"Missing · {key}", count) for key, count in summary["missing"].items())
        self.addTab(DataTable(["Measure", "Value"], rows), "Overview")
        self.addTab(csv_view(folder, (
            ("Column statistics", "columns.csv"),
            ("Numeric distributions", "numeric_summary.csv"),
            ("Category counts", "categorical_counts.csv"),
        )), "Tables")
        self.addTab(Figure(folder / "distributions.png"), "Distributions")

    def show_models(self, folder):
        report = read_json(folder / "comparison.json")
        self.addTab(model_comparisons(report), "Comparison")
        tuning = read_json(folder / "tuning.json")
        self.addTab(search_view(tuning["models"], tuning["metric"]), "Tuning")
        reduced = []
        for row in report["runs"]:
            details = row["reduction"]
            if details:
                total = details.get("cumulative_explained_variance")
                ratios = details.get("explained_variance_ratio", ())
                reduced.append((
                    name_for(row["model"]), name_for(row["representation"]), details["input_features"],
                    details["retained_components"], "—" if total is None else f"{total:.2%}",
                    ", ".join(f"{value:.2%}" for value in ratios),
                ))
        if reduced:
            self.addTab(DataTable(
                ["Model", "Method", "Input columns", "Components", "Explained variance", "Variance by component"],
                reduced,
            ), "PCA and LDA")
        self.addTab(Figure(folder / "holdout.png"), "Holdout figure")

    def show_clusters(self, folder):
        report = read_json(folder / "comparison.json")
        keys = ("algorithm", "stage", "clusters", "fit_rows", "silhouette", "davies_bouldin", "fit_seconds")
        headers = [name_for(key) for key in keys]
        rows = [[name_for(row[key]) if key == "algorithm" else row[key] for key in keys] for row in report["runs"]]
        profiles = [(name_for(key), f"{key}_profiles.csv") for key in report["searches"]]
        self.addTab(DataTable(headers, rows), "Comparison")
        self.addTab(search_view(report["searches"]), "Tuning")
        self.addTab(csv_view(folder, profiles), "Profiles")
        self.addTab(Figure(folder / "cluster_projection.png"), "PCA projection")
        self.addTab(Figure(folder / "dendrogram.png"), "Dendrogram")

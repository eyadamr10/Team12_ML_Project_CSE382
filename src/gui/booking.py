from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from src.booking_data import MONTHS
from src.config import ROOT, TASKS
from src.gui.results import name_for
from src.inference import booking_frame, load_booking, load_model, predict_booking
from src.preprocessing import BOOKING_FEATURES, BOOKING_NUMERIC

FIELD_LABELS = {
    "LeadTime": "Lead time (days)",
    "StaysInWeekendNights": "Weekend nights",
    "StaysInWeekNights": "Weekday nights",
    "Adults": "Adults",
    "Children": "Children",
    "Babies": "Babies",
    "ArrivalDateMonth": "Arrival month",
    "Meal": "Meal plan",
    "MarketSegment": "Market segment",
    "DistributionChannel": "Distribution channel",
    "ReservedRoomType": "Reserved room type",
}
CATEGORY_HINTS = {
    "Meal": "e.g. BB",
    "MarketSegment": "e.g. Online TA",
    "DistributionChannel": "e.g. TA/TO",
    "ReservedRoomType": "e.g. A",
}


def prediction_for(artifacts, values, tasks):
    features = booking_frame(values)
    results = {}
    for task in tasks:
        try:
            bundle = load_model(artifacts, task)
        except FileNotFoundError:
            raise ValueError(f"Train the {task} models on the Models tab first.") from None
        results[task] = predict_booking(bundle, features, task)
    return results


class BookingPage(QWidget):
    def __init__(self, artifacts, run_job, show_status):
        super().__init__()
        self.artifacts = artifacts
        self.run_job = run_job
        self.show_status = show_status
        self.fields = {}

        layout = QHBoxLayout(self)
        layout.setSpacing(20)
        form_panel = QFrame()
        form_panel.setObjectName("panel")
        form_layout = QVBoxLayout(form_panel)
        form_layout.addWidget(QLabel("Booking at entry", objectName="sectionTitle"))
        actions = QHBoxLayout()
        for name, callback in (("Use example", self.use_example), ("Open booking JSON", self.open_json), ("Clear", self.clear)):
            button = QPushButton(name)
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch()
        form_layout.addLayout(actions)

        form = QFormLayout()
        form.setVerticalSpacing(7)
        for key in BOOKING_FEATURES:
            if key == "ArrivalDateMonth":
                field = QComboBox()
                field.addItems(["", *MONTHS])
            else:
                field = QLineEdit()
                if key in BOOKING_NUMERIC:
                    field.setValidator(QIntValidator(0, 2_147_483_647, field))
                else:
                    field.setPlaceholderText(CATEGORY_HINTS[key])
            field.setObjectName(key)
            label = QLabel(FIELD_LABELS[key])
            label.setBuddy(field)
            self.fields[key] = field
            form.addRow(label, field)
        form_layout.addLayout(form)
        form_layout.addWidget(QLabel("Leave a field blank if it’s unknown.", objectName="muted"))
        form_layout.addStretch()

        result_panel = QFrame()
        result_panel.setObjectName("panel")
        result_layout = QVBoxLayout(result_panel)
        result_layout.addWidget(QLabel("Prediction", objectName="sectionTitle"))
        controls = QHBoxLayout()
        self.task = QComboBox()
        for label, value in (("ADR and cancellation", "all"), ("ADR only", "regression"), ("Cancellation only", "classification")):
            self.task.addItem(label, value)
        self.task.setAccessibleName("Prediction task")
        self.predict_button = QPushButton("Predict", objectName="primary")
        self.predict_button.clicked.connect(self.predict)
        controls.addWidget(self.task, 1)
        controls.addWidget(self.predict_button)
        result_layout.addLayout(controls)
        self.result = QLabel("Enter a booking or use the example.", objectName="prediction")
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        result_layout.addWidget(self.result)
        result_layout.addStretch()
        layout.addWidget(form_panel, 3)
        layout.addWidget(result_panel, 2)

    def set_booking(self, values):
        for key, field in self.fields.items():
            value = values.get(key)
            text = "" if value is None else str(value)
            if isinstance(field, QComboBox):
                field.setCurrentText(text.strip().title())
            else:
                field.setText(text)

    def use_example(self):
        self.load_json(ROOT / "examples" / "booking.json")

    def open_json(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open booking JSON", "", "JSON files (*.json)")
        if name:
            self.load_json(Path(name))

    def load_json(self, path):
        try:
            values = load_booking(path)
            booking_frame(values)
        except (OSError, ValueError) as error:
            self.show_status(str(error))
            return
        self.set_booking(values)
        self.result.setText("Booking loaded. Select Predict to see the result.")
        self.show_status("")

    def clear(self):
        self.set_booking({})
        self.result.setText("Enter a booking or use the example.")
        self.show_status("")

    def predict(self):
        task = self.task.currentData()
        tasks = TASKS if task == "all" else (task,)
        values = {
            key: field.currentText() if isinstance(field, QComboBox) else field.text()
            for key, field in self.fields.items()
        }
        self.result.setText("Calculating…")
        self.run_job(
            "Calculating prediction…",
            lambda: prediction_for(self.artifacts, values, tasks),
            self.show_results,
            self.result.setText,
        )

    def show_results(self, results):
        blocks = []
        for task, result in results.items():
            metrics = result["test"]
            if task == "regression":
                result_lines = [
                    f"Estimated ADR  {result['ADR']:,.2f}",
                    f"Holdout  MAE {metrics['mae']:.2f}  ·  RMSE {metrics['rmse']:.2f}  ·  R² {metrics['r2']:.3f}",
                ]
            else:
                decision = "Likely to cancel" if result["IsCanceled"] else "Unlikely to cancel"
                result_lines = [
                    f"{decision}  ·  IsCanceled = {result['IsCanceled']}",
                    f"Cancellation probability  {result['cancellation_probability']:.1%}",
                    f"Holdout  F1 {metrics['f1']:.3f}  ·  ROC AUC {metrics['roc_auc']:.3f}",
                ]
            model = name_for(result["model"])
            result_lines.insert(1, f"{model}  ·  {result['stage']}")
            blocks.append("\n".join(result_lines))
        self.result.setText("\n\n".join(blocks))

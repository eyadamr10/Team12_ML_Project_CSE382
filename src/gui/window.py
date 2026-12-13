from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)
from threadpoolctl import threadpool_limits

from src.booking_data import load_h2
from src.clustering import run_clustering
from src.config import ARTIFACTS, OUTPUTS
from src.exploration import analyze
from src.gui.booking import BookingPage
from src.gui.results import ReportTabs
from src.supervised import run_supervised

STYLE = """
QMainWindow, QWidget#workspace { background: #f1f4f6; color: #192c37; }
QLabel { color: #192c37; }
QLabel#sectionTitle { font-size: 19px; font-weight: 600; }
QLabel#muted { color: #526776; }
QLabel#prediction { padding: 13px 12px; border-left: 3px solid #126c65; background: #edf6f4; }
QFrame#panel { background: white; border: 1px solid #d2dde3; border-radius: 6px; }
QPushButton, QLineEdit, QComboBox {
    color: #192c37; background: white; border: 1px solid #a8bcc7;
    padding: 5px 10px; border-radius: 4px; min-height: 18px;
}
QPushButton:hover { background: #edf6f4; }
QPushButton#primary { background: #126c65; color: white; border-color: #126c65; }
QPushButton#primary:hover { background: #0b5650; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus { border: 2px solid #126c65; padding: 4px 9px; }
QPushButton:disabled, QPushButton#primary:disabled { color: #526776; background: #d2dde3; border-color: #d2dde3; }
QTabWidget::pane { border: 1px solid #d2dde3; background: white; }
QTabBar::tab {
    background: #e5ecf0; color: #192c37; padding: 7px 15px; border-bottom: 2px solid transparent;
}
QTabBar::tab:selected { background: white; border-bottom-color: #126c65; }
QTabBar::tab:focus { border-bottom-color: #192c37; }
QTableWidget {
    background: white; color: #192c37; alternate-background-color: #f1f4f6;
    border: 1px solid #d2dde3; selection-background-color: #126c65; selection-color: white;
}
QTableWidget::item { padding: 4px 8px; }
QHeaderView::section { background: #e5ecf0; color: #192c37; border: 0; padding: 5px 8px; }
"""


class Job(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, action, parent):
        super().__init__(parent)
        self.action = action

    def run(self):
        try:
            with threadpool_limits(limits=2):
                result = self.action()
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)
        else:
            self.succeeded.emit(result)


class HotelWindow(QMainWindow):
    def __init__(self, outputs=OUTPUTS, artifacts=ARTIFACTS):
        super().__init__()
        self.outputs = outputs
        self.artifacts = artifacts
        self.job = None
        self.job_buttons = []
        self.setWindowTitle("City Hotel · H2 booking demand")
        self.resize(1020, 720)
        self.setMinimumSize(780, 550)
        self.setStyleSheet(STYLE)

        workspace = QWidget(objectName="workspace")
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(20, 14, 20, 10)
        heading = QLabel("City Hotel")
        font = QFont()
        font.setFamilies(["Georgia", "DejaVu Serif", "serif"])
        font.setPointSize(26)
        heading.setFont(font)
        layout.addWidget(heading)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.status = QLabel("", objectName="muted")
        self.status.setWordWrap(True)
        self.status.setAccessibleName("Operation status")
        self.status.setMinimumHeight(22)
        layout.addWidget(self.status)
        self.setCentralWidget(workspace)

        self.booking = BookingPage(artifacts, self.run_job, self.show_status)
        self.job_buttons.append(self.booking.predict_button)
        booking_scroll = QScrollArea()
        booking_scroll.setWidgetResizable(True)
        booking_scroll.setWidget(self.booking)
        self.tabs.addTab(booking_scroll, "Booking")

        self.dataset = self.report_page("Dataset", "Run analysis", self.analyze)
        self.models = self.report_page("Models", "Train selected task", self.train)
        self.clusters = self.report_page("Clustering", "Run clustering", self.cluster)
        self.refresh_reports()

    def report_page(self, title, action, callback):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        if title == "Models":
            self.model_task = QComboBox()
            self.model_task.setAccessibleName("Training task")
            self.model_task.addItem("ADR regression", "regression")
            self.model_task.addItem("Cancellation classification", "classification")
            self.model_task.currentIndexChanged.connect(self.refresh_models)
            controls.addWidget(self.model_task)
        controls.addStretch()
        refresh = QPushButton("Reload saved results")
        refresh.clicked.connect(self.refresh_reports)
        controls.addWidget(refresh)
        button = QPushButton(action, objectName="primary")
        button.clicked.connect(callback)
        controls.addWidget(button)
        self.job_buttons.extend([button, refresh])
        layout.addLayout(controls)
        report = ReportTabs()
        layout.addWidget(report)
        self.tabs.addTab(page, title)
        return report

    def refresh_models(self):
        self.models.refresh(self.outputs / self.model_task.currentData(), "models")

    def refresh_reports(self):
        self.dataset.refresh(self.outputs / "eda", "dataset")
        self.refresh_models()
        self.clusters.refresh(self.outputs / "clustering", "clustering")

    def analyze(self):
        self.run_job(
            "Analyzing City Hotel bookings…", lambda: analyze(load_h2(), self.outputs / "eda"),
            lambda _: self.dataset.refresh(self.outputs / "eda", "dataset"),
        )

    def train(self):
        task = self.model_task.currentData()
        self.run_job(
            f"Training {task} models and running the parameter search…",
            lambda: run_supervised(load_h2(), task, self.outputs / task, self.artifacts),
            lambda _: self.refresh_models(),
        )

    def cluster(self):
        self.run_job(
            "Running clustering and parameter searches…",
            lambda: run_clustering(load_h2(), self.outputs / "clustering", self.artifacts),
            lambda _: self.clusters.refresh(self.outputs / "clustering", "clustering"),
        )

    def show_status(self, message):
        self.status.setText(message)

    def run_job(self, message, action, on_success, on_error=None):
        if self.job is not None:
            return
        self.show_status(message)
        self._on_success = on_success
        self._on_error = on_error
        self.booking.setEnabled(False)
        for button in self.job_buttons:
            button.setEnabled(False)
        self.job = Job(action, self)
        self.job.succeeded.connect(self.job_succeeded)
        self.job.failed.connect(self.job_failed)
        self.job.finished.connect(self.job_finished)
        self.job.start()

    @Slot(object)
    def job_succeeded(self, result):
        self._on_success(result)
        self.show_status("Done.")

    @Slot(str)
    def job_failed(self, message):
        self.show_status(message)
        if self._on_error is not None:
            self._on_error(message)

    @Slot()
    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        self._on_success = self._on_error = None
        self.booking.setEnabled(True)
        for button in self.job_buttons:
            button.setEnabled(True)

    def closeEvent(self, event):
        if self.job is None:
            super().closeEvent(event)
        else:
            self.show_status("Wait for the current operation to finish before closing.")
            event.ignore()

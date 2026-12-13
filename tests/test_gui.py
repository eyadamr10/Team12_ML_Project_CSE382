import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep


@unittest.skipUnless(find_spec("PySide6"), "Install the gui extra to run desktop tests.")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src.gui.window import HotelWindow

        cls.app = QApplication.instance() or QApplication([])
        cls.window_type = HotelWindow

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.window = self.window_type(self.root / "outputs", self.root / "artifacts")
        self.addCleanup(self.window.close)

    def wait_for_job(self):
        deadline = monotonic() + 10
        while self.window.job is not None and monotonic() < deadline:
            self.app.processEvents()
            sleep(.02)
        self.assertIsNone(self.window.job)

    def test_fresh_workspace_and_booking_example(self):
        self.assertEqual(
            [self.window.tabs.tabText(i) for i in range(4)],
            ["Booking", "Dataset", "Models", "Clustering"],
        )
        self.assertEqual(self.window.models.tabText(0), "Results")
        booking = self.window.booking
        booking.use_example()
        self.assertEqual(booking.fields["LeadTime"].text(), "45")
        self.assertEqual(booking.fields["ArrivalDateMonth"].currentText(), "July")
        booking.clear()
        self.assertEqual(booking.fields["LeadTime"].text(), "")
        self.assertEqual(booking.fields["ArrivalDateMonth"].currentText(), "")

    def test_job_returns_results_and_enables_controls(self):
        results = []
        self.window.run_job("Working…", lambda: 7, results.append)
        self.assertFalse(self.window.booking.predict_button.isEnabled())
        self.wait_for_job()
        self.assertEqual(results, [7])
        self.assertTrue(self.window.booking.predict_button.isEnabled())

    def test_missing_artifact_shows_how_to_train(self):
        booking = self.window.booking
        booking.use_example()
        booking.predict()
        self.wait_for_job()
        self.assertIn("Models tab", booking.result.text())
        self.assertTrue(booking.predict_button.isEnabled())

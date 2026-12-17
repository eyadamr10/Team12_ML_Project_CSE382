import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.booking_data import SOURCE_COLUMNS, load_h2
from src.clustering import SEGMENT_FEATURES
from src.config import ROOT, TARGETS
from src.inference import booking_frame, load_booking, load_model, predict_booking
from src.preprocessing import BOOKING_FEATURES
from src.regression import REGRESSION_FIT_LIMIT, regression_fit_rows, regression_models
from src.storage import save_pipeline
from src.supervised import make_model, split_bookings


class DataProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_h2()

    def test_source_schema_and_missing_values(self):
        self.assertEqual(self.data.shape, (79_330, 31))
        self.assertEqual(tuple(self.data.columns), SOURCE_COLUMNS)
        self.assertEqual(self.data["Children"].isna().sum(), 4)
        self.assertEqual(self.data["Company"].isna().sum(), 75_641)

    def test_identical_predictors_cannot_cross_evaluation_boundaries(self):
        features, development, test, folds = split_bookings(self.data)
        groups = pd.util.hash_pandas_object(features, index=False)
        self.assertEqual(len(development) + len(test), len(self.data))
        self.assertEqual(len(folds), 3)
        self.assertTrue(set(groups.iloc[development]).isdisjoint(groups.iloc[test]))
        dev_groups = groups.iloc[development]
        for fit, validation in folds:
            self.assertEqual(len(fit) + len(validation), len(development))
            self.assertTrue(set(dev_groups.iloc[fit]).isdisjoint(dev_groups.iloc[validation]))
            regression_fit = regression_fit_rows(fit)
            self.assertEqual(len(regression_fit), REGRESSION_FIT_LIMIT)
            self.assertTrue(set(regression_fit) <= set(fit))
            np.testing.assert_array_equal(regression_fit, regression_fit_rows(fit))

    def test_model_allowlists_exclude_targets_and_post_booking_fields(self):
        excluded = set(TARGETS.values()) | {
            "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
            "BookingChanges", "DaysInWaitingList", "DepositType",
        }
        self.assertTrue(excluded.isdisjoint(BOOKING_FEATURES))
        self.assertTrue(excluded.isdisjoint(SEGMENT_FEATURES))


class InferenceTests(unittest.TestCase):
    def test_valid_partial_booking(self):
        frame = booking_frame({"ArrivalDateMonth": " july ", "LeadTime": "45"})
        self.assertEqual(tuple(frame.columns), BOOKING_FEATURES)
        self.assertEqual(frame.at[0, "ArrivalDateMonth"], "July")
        self.assertEqual(frame.at[0, "LeadTime"], 45)
        self.assertTrue(pd.isna(frame.at[0, "Children"]))

    def test_invalid_booking(self):
        invalid_bookings = (
            {}, [], {"ADR": 120}, {"Adults": -1}, {"Adults": "inf"},
            {"Adults": True}, {"Adults": 1.5}, {"ArrivalDateMonth": "Jul"},
            {"MarketSegment": 5},
        )
        for values in invalid_bookings:
            with self.subTest(values=values), self.assertRaises(ValueError):
                booking_frame(values)

    def test_saved_pipeline_accepts_missing_and_unseen_inputs(self):
        booking = load_booking(ROOT / "examples" / "booking.json")
        x_fit = pd.concat([
            booking_frame(booking),
            booking_frame(booking | {"LeadTime": 90, "Adults": 1}),
            booking_frame(booking | {"LeadTime": 10, "ReservedRoomType": "D"}),
        ])
        estimator, _ = regression_models()["ridge"]
        pipeline = make_model(estimator)
        with threadpool_limits(limits=2):
            pipeline.fit(x_fit, [100.0, 120.0, 140.0])
        result = {"model": "ridge", "stage": "baseline", "representation": "original", "test": {"mae": 1.0}}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            save_pipeline(path / "regression.joblib", {"pipeline": pipeline, "result": result})
            bundle = load_model(path, "regression")
            prediction = predict_booking(bundle, booking_frame({"Meal": "Unknown package"}), "regression")
        self.assertEqual(prediction["model"], "ridge")
        self.assertTrue(np.isfinite(prediction["ADR"]))


if __name__ == "__main__":
    unittest.main()

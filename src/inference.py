import json
import math

import joblib
import numpy as np
import pandas as pd

from src.booking_data import MONTHS
from src.preprocessing import BOOKING_CATEGORICAL, BOOKING_FEATURES, BOOKING_NUMERIC


def booking_frame(booking):
    if not isinstance(booking, dict):
        raise ValueError("Booking input must be a JSON object.")
    unknown = booking.keys() - set(BOOKING_FEATURES)
    if unknown:
        raise ValueError(f"Unknown booking fields: {', '.join(sorted(unknown))}")

    record = {}
    for name in BOOKING_NUMERIC:
        value = booking.get(name)
        if value is None or value == "":
            record[name] = np.nan
            continue
        try:
            number = float(value)
            if isinstance(value, bool) or not math.isfinite(number) or number < 0 or not number.is_integer():
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{name} must be a nonnegative whole number.") from None
        record[name] = number

    for name in BOOKING_CATEGORICAL:
        value = booking.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{name} must be text.")
        record[name] = (value or "").strip() or np.nan
    if pd.notna(record["ArrivalDateMonth"]):
        month = record["ArrivalDateMonth"].title()
        if month not in MONTHS:
            raise ValueError("ArrivalDateMonth must be a full English month name.")
        record["ArrivalDateMonth"] = month
    if all(pd.isna(value) for value in record.values()):
        raise ValueError("Enter at least one booking field.")
    return pd.DataFrame([record], columns=BOOKING_FEATURES)


def load_booking(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(artifacts, task):
    path = artifacts / f"{task}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"No saved {task} model. Run 'uv run python main.py train --task {task}'.")
    return joblib.load(path)


def predict_booking(bundle, features, task):
    pipeline = bundle["pipeline"]
    result = bundle["result"]
    predicted = pipeline.predict(features)[0]
    prediction = {
        "model": result["model"], "stage": result["stage"],
        "representation": result["representation"], "test": result["test"],
    }
    if task == "regression":
        prediction["ADR"] = round(float(predicted), 2)
    else:
        prediction["IsCanceled"] = int(predicted)
        prediction["cancellation_probability"] = round(float(pipeline.predict_proba(features)[0, 1]), 4)
    return prediction

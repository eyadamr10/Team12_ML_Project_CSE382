from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BOOKING_NUMERIC = (
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
)
BOOKING_CATEGORICAL = (
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType",
)
BOOKING_FEATURES = BOOKING_NUMERIC + BOOKING_CATEGORICAL


def make_preprocessor(numeric=BOOKING_NUMERIC, categorical=BOOKING_CATEGORICAL):
    numeric_steps = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="(missing)"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer([
        ("numeric", numeric_steps, list(numeric)),
        ("categorical", categorical_steps, list(categorical)),
    ])

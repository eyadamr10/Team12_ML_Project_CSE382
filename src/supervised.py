from time import perf_counter

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.config import SEED
from src.preprocessing import BOOKING_FEATURES
from src.reduction import reduction_experiments


def split_bookings(data):
    features = data.loc[:, list(BOOKING_FEATURES)]
    groups = pd.util.hash_pandas_object(features, index=False)
    labels = data["IsCanceled"]
    holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    development, test = next(holdout.split(features, labels, groups))
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(features.iloc[development], labels.iloc[development], groups.iloc[development]))
    return features, development, test, folds

from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.evaluation import SCORING, cv_metrics
from src.preprocessing import BOOKING_FEATURES, make_preprocessor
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


def make_model(estimator, reduction="passthrough"):
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("reduction", reduction),
        ("estimator", clone(estimator)),
    ])


def validate(pipeline, features, target, folds, task):
    scores = cross_validate(pipeline, features, target, cv=folds, scoring=SCORING[task], error_score="raise")
    return cv_metrics(scores, task), float(scores["fit_time"].mean())


def describe_run(name, stage, representation, pipeline, scores, fold_fit_seconds):
    return {
        "model": name,
        "stage": stage,
        "representation": representation,
        "preprocessing": "numeric median + standard scale; categorical missing token + one-hot",
        "params": pipeline.named_steps["estimator"].get_params(),
        "cv": scores,
        "mean_fold_fit_seconds": fold_fit_seconds,
    }


def baseline_run(name, estimator, x_dev, y_dev, folds, task):
    pipeline = make_model(estimator)
    scores, seconds = validate(pipeline, x_dev, y_dev, folds, task)
    return describe_run(name, "baseline", "original", pipeline, scores, seconds), pipeline

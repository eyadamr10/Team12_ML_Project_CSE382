from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.classification import classification_models
from src.config import SEED, TARGETS
from src.evaluation import SCORING, SELECTION_METRIC, cv_metrics, test_metrics
from src.preprocessing import BOOKING_FEATURES, make_preprocessor
from src.reduction import reduction_details, reduction_experiments
from src.regression import regression_fit_rows, regression_models
from src.storage import save_pipeline, write_comparison, write_json
from src.supervised_figures import plot_evaluation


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


def tune_model(name, pipeline, space, x_dev, y_dev, folds, task, metric):
    grid = GridSearchCV(
        pipeline, {f"estimator__{param}": values for param, values in space.items()},
        cv=folds, scoring=SCORING[task], refit=False, error_score="raise",
    )
    started = perf_counter()
    grid.fit(x_dev, y_dev)
    results = grid.cv_results_
    best = int(results[f"mean_test_{metric}"].argmax())
    tuned = clone(pipeline).set_params(**results["params"][best])
    scores = cv_metrics(results, task, best)
    run = (
        describe_run(name, "tuned", "original", tuned, scores, float(results["mean_fit_time"][best])),
        tuned,
    )
    search = {
        "space": space,
        "best_params": tuned.named_steps["estimator"].get_params(),
        "best_cv_score": scores[metric]["mean"],
        "search_seconds": perf_counter() - started,
        "candidates": [
            {
                "params": {key.removeprefix("estimator__"): value for key, value in params.items()},
                "cv": cv_metrics(results, task, index),
                "mean_fold_fit_seconds": float(results["mean_fit_time"][index]),
            }
            for index, params in enumerate(results["params"])
        ],
    }
    return run, search


def reduction_runs(runs, x_dev, y_dev, folds, task):
    reduced = []
    for name, representation, reducer in reduction_experiments(task):
        estimator = next(
            pipeline.named_steps["estimator"] for row, pipeline in runs
            if row["model"] == name and row["stage"] == "tuned"
        )
        pipeline = make_model(estimator, reducer)
        scores, seconds = validate(pipeline, x_dev, y_dev, folds, task)
        reduced.append((describe_run(name, "tuned", representation, pipeline, scores, seconds), pipeline))
    return reduced


def select_model(runs, task, metric):
    direction = -1 if task == "regression" else 1
    return max(runs, key=lambda item: direction * item[0]["cv"][metric]["mean"])


def evaluate_holdout(runs, x_fit, y_fit, x_test, y_test, task, artifacts):
    for row, pipeline in runs:
        started = perf_counter()
        pipeline.fit(x_fit, y_fit)
        row["development_fit_seconds"] = perf_counter() - started
        row["reduction"] = reduction_details(pipeline, row["representation"])
        row["test"] = test_metrics(pipeline, x_test, y_test, task)
        if row["representation"] != "original":
            name = f"{task}_{row['model']}_{row['representation']}.joblib"
            save_pipeline(artifacts / name, pipeline)


def write_supervised_report(data, task, split, folds, refit_rows, metric, runs, searches, selected, selected_pipeline,
                            x_test, y_test, output, artifacts):
    _, development, test, _ = split
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "task": task, "features": list(BOOKING_FEATURES),
        "development_rows": len(development), "held_out_rows": len(test),
        "development_cancellation_rate": float(data["IsCanceled"].iloc[development].mean()),
        "cv_validation_rows": [len(validation) for _, validation in folds],
        "cv_fit_rows": [len(fit) for fit, _ in folds],
        "development_refit_rows": len(refit_rows),
        "selection_metric": metric, "runs": [row for row, _ in runs],
    }
    report["selected"] = selected
    report["held_out_cancellation_rate"] = float(data["IsCanceled"].iloc[test].mean())
    save_pipeline(artifacts / f"{task}.joblib", {"pipeline": selected_pipeline, "result": selected})
    plot_evaluation(selected_pipeline, x_test, y_test, task, output / "holdout.png")
    write_json(output / "tuning.json", {"metric": metric, "models": searches})

    write_comparison(output / "comparison.csv", report["runs"])
    write_json(output / "comparison.json", report)
    return report


def run_supervised(data, task, output, artifacts):
    split = split_bookings(data)
    features, development, test, folds = split
    target = data[TARGETS[task]]
    x_dev, y_dev = features.iloc[development], target.iloc[development]
    models = regression_models() if task == "regression" else classification_models()
    refit_rows = np.arange(len(development))
    if task == "regression":
        folds = [(regression_fit_rows(fit), validation) for fit, validation in folds]
        refit_rows = regression_fit_rows(refit_rows)

    metric = SELECTION_METRIC[task]
    runs, searches = [], {}
    for name, (estimator, space) in models.items():
        baseline, pipeline = baseline_run(name, estimator, x_dev, y_dev, folds, task)
        runs.append((baseline, pipeline))
        tuned, searches[name] = tune_model(name, pipeline, space, x_dev, y_dev, folds, task, metric)
        runs.append(tuned)
    runs.extend(reduction_runs(runs, x_dev, y_dev, folds, task))

    selected, selected_pipeline = select_model(runs, task, metric)
    x_test, y_test = features.iloc[test], target.iloc[test]
    x_fit, y_fit = x_dev.iloc[refit_rows], y_dev.iloc[refit_rows]
    evaluate_holdout(runs, x_fit, y_fit, x_test, y_test, task, artifacts)
    return write_supervised_report(
        data, task, split, folds, refit_rows, metric, runs, searches, selected, selected_pipeline,
        x_test, y_test, output, artifacts,
    )

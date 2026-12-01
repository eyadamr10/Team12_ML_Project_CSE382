import numpy as np
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.config import SEED

REGRESSION_FIT_LIMIT = 8_000


def regression_fit_rows(indices):
    if len(indices) <= REGRESSION_FIT_LIMIT:
        return indices
    generator = np.random.default_rng(SEED)
    return np.sort(generator.choice(indices, size=REGRESSION_FIT_LIMIT, replace=False))


def ridge_model():
    return Ridge(), {"alpha": [0.01, 1.0, 100.0, 1000.0]}


def decision_tree_model():
    return (
        DecisionTreeRegressor(random_state=SEED),
        {"max_depth": [8, 16, None], "min_samples_leaf": [5, 25]},
    )


def svr_model():
    return (
        SVR(kernel="rbf", cache_size=512),
        {"C": [10.0, 50.0], "epsilon": [2.0, 5.0]},
    )


def regression_models():
    return {
        "ridge": ridge_model(),
        "decision_tree": decision_tree_model(),
        "svr": svr_model(),
    }

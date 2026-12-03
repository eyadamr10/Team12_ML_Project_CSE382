from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


def classification_models():
    return {
        "logistic_regression": logistic_regression_model(),
        "decision_tree": decision_tree_model(),
        "random_forest": random_forest_model(),
    }


def logistic_regression_model():
    return (
        LogisticRegression(max_iter=1000, random_state=SEED),
        {"C": [0.01, 0.1, 1.0, 10.0]},
    )


def decision_tree_model():
    return (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [8, 16, None], "min_samples_leaf": [5, 25]},
    )


def random_forest_model():
    return (
        RandomForestClassifier(random_state=SEED),
        {"max_depth": [12, 24], "min_samples_leaf": [2, 10]},
    )

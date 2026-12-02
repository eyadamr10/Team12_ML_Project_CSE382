from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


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

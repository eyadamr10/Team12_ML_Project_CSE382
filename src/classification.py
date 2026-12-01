from sklearn.linear_model import LogisticRegression

from src.config import SEED


def logistic_regression_model():
    return (
        LogisticRegression(max_iter=1000, random_state=SEED),
        {"C": [0.01, 0.1, 1.0, 10.0]},
    )

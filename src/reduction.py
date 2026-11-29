from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

PCA_VARIANCE = 0.90


def reduction_experiments(task):
    if task != "classification":
        return []
    return [
        ("logistic_regression", "pca", PCA(n_components=PCA_VARIANCE, svd_solver="full")),
        ("decision_tree", "pca", PCA(n_components=PCA_VARIANCE, svd_solver="full")),
        ("logistic_regression", "lda", LinearDiscriminantAnalysis(n_components=1)),
    ]


def reduction_details(pipeline, representation):
    if representation == "original":
        return {}
    fitted = pipeline.named_steps["reduction"]
    details = {"input_features": int(fitted.n_features_in_)}
    if representation == "pca":
        ratios = fitted.explained_variance_ratio_
        details.update(
            retained_components=int(fitted.n_components_),
            explained_variance_ratio=ratios.tolist(),
            cumulative_explained_variance=float(ratios.sum()),
        )
    else:
        details["retained_components"] = 1
    return details

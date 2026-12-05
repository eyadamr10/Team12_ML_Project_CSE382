from time import perf_counter

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid

from src.config import SEED
from src.exploration import plt
from src.preprocessing import BOOKING_NUMERIC, make_preprocessor
from src.storage import write_comparison, write_json

SEGMENT_CATEGORICAL = ("MarketSegment",)
SEGMENT_FEATURES = BOOKING_NUMERIC + SEGMENT_CATEGORICAL
HIERARCHY_ROWS = 3_500
SCORE_ROWS = 2_000
MIN_SEGMENT_SHARE = 0.02


def kmeans_model():
    return (
        KMeans, {"n_clusters": 3, "n_init": 10, "random_state": SEED},
        {"n_clusters": [2, 3, 4, 5, 6]},
    )


def agglomerative_model():
    return (
        AgglomerativeClustering, {"n_clusters": 3, "linkage": "ward"},
        {"n_clusters": [2, 3, 4, 5, 6], "linkage": ["ward", "average"]},
    )


def gmm_model():
    return (
        GaussianMixture,
        {"n_components": 3, "covariance_type": "diag", "reg_covar": 0.001, "random_state": SEED},
        {"n_components": [2, 3, 4, 5, 6], "reg_covar": [0.001, 0.05]},
    )


def cluster_models():
    return {
        "kmeans": kmeans_model(),
        "agglomerative": agglomerative_model(),
        "gmm": gmm_model(),
    }


def cluster_run(factory, params, fit_data, scoring_data, distances):
    estimator = factory(**params)
    started = perf_counter()
    labels = estimator.fit_predict(fit_data)
    seconds = perf_counter() - started
    score_labels = labels[:len(scoring_data)]
    counts = np.bincount(score_labels)
    expected = params.get("n_clusters", params.get("n_components"))
    smallest_share = float(counts.min() / len(score_labels)) if len(counts) == expected else 0.0
    valid = 1 < len(np.unique(score_labels)) < len(score_labels)
    return estimator, labels, {
        "params": params, "fit_rows": len(fit_data), "fit_seconds": seconds,
        "clusters": int(np.unique(labels).size),
        "silhouette": float(silhouette_score(distances, score_labels, metric="precomputed")) if valid else None,
        "davies_bouldin": float(davies_bouldin_score(scoring_data, score_labels)) if valid else None,
        "smallest_scoring_cluster_share": smallest_share,
    }


def cluster_profiles(bookings, labels):
    groups = bookings.assign(cluster=labels).groupby("cluster")
    profiles = groups[list(BOOKING_NUMERIC)].median().add_suffix("_median")
    profiles["bookings"] = groups.size()
    profiles["share"] = profiles["bookings"] / len(bookings)
    top_market = groups["MarketSegment"].agg(lambda values: values.fillna("(missing)").value_counts().idxmax())
    profiles["top_market_segment"] = top_market
    for label, market in top_market.items():
        values = groups.get_group(label)["MarketSegment"].fillna("(missing)")
        profiles.loc[label, "top_market_segment_share"] = values.eq(market).mean()
    return profiles


def prepare_segments(data):
    bookings = data.loc[:, list(SEGMENT_FEATURES)].sample(frac=1, random_state=SEED)
    preprocessor = make_preprocessor(BOOKING_NUMERIC, SEGMENT_CATEGORICAL)
    prepared = preprocessor.fit_transform(bookings)
    scoring_data = prepared[:SCORE_ROWS]
    distances = pairwise_distances(scoring_data)
    np.fill_diagonal(distances, 0)

    pca = PCA(n_components=2, svd_solver="full").fit(prepared)
    coordinates = pca.transform(scoring_data)
    return bookings, preprocessor, prepared, scoring_data, distances, pca, coordinates


def search_algorithm(name, factory, defaults, space, fit_data, scoring_data, distances):
    baseline = cluster_run(factory, defaults, fit_data, scoring_data, distances)

    trials = []
    for params in ParameterGrid(space):
        configuration = defaults | params
        run = baseline if configuration == defaults else cluster_run(
            factory, configuration, fit_data, scoring_data, distances
        )
        trials.append(run)

    candidates = [
        run for run in trials
        if run[2]["silhouette"] is not None
        and run[2]["smallest_scoring_cluster_share"] >= MIN_SEGMENT_SHARE
    ]
    if not candidates:
        raise ValueError(f"No {name} configuration meets the minimum scoring cluster share.")
    estimator, labels, best = max(
        candidates, key=lambda run: (run[2]["silhouette"], -run[2]["davies_bouldin"])
    )
    search = {"space": space, "best_params": best["params"], "candidates": [run[2] for run in trials]}
    return baseline[2], best, estimator, labels, search

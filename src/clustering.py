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
from src.storage import save_pipeline, write_comparison, write_json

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


def save_cluster_outputs(name, profiles, preprocessor, pca, estimator, fit_bookings, labels, output, artifacts):
    profiles.to_csv(output / f"{name}_profiles.csv")
    save_pipeline(artifacts / f"cluster_{name}.joblib", {
        "preprocess": preprocessor, "pca": pca, "estimator": estimator,
        "feature_names": SEGMENT_FEATURES, "fit_row_indices": fit_bookings.index.to_numpy(),
        "fit_labels": labels,
    })


def plot_projection_panel(axis, coordinates, labels, name, best):
    axis.scatter(
        coordinates[:, 0], coordinates[:, 1], c=labels[:SCORE_ROWS],
        cmap="tab10", s=9, alpha=.55, linewidths=0,
    )
    axis.set(title=f"{name} ({best['clusters']} clusters)", xlabel="PC1", ylabel="PC2")


def plot_dendrogram(fit_data, best, output):
    tree, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    dendrogram(
        linkage(fit_data, method=best["params"]["linkage"]),
        truncate_mode="lastp", p=24, leaf_rotation=45, ax=ax,
    )
    ax.set(title="Agglomerative clustering dendrogram", xlabel="Branch or booking count", ylabel="Distance")
    tree.savefig(output / "dendrogram.png", dpi=150)
    plt.close(tree)


def write_cluster_report(figure, pca, scoring_data, rows, searches, output):
    report = {
        "features": list(SEGMENT_FEATURES),
        "preprocessing": "numeric median + standard scale; categorical missing token + one-hot",
        "scoring_rows": len(scoring_data),
        "criterion": "maximize silhouette; break ties with lower Davies–Bouldin",
        "minimum_scoring_cluster_share": MIN_SEGMENT_SHARE,
        "runs": rows,
        "searches": searches,
    }
    ratios = pca.explained_variance_ratio_
    report["pca_explained_variance_ratio"] = ratios.tolist()
    figure.suptitle(f"Cluster comparison in the same PCA projection ({ratios.sum():.1%} of variance)")
    figure.savefig(output / "cluster_projection.png", dpi=150)
    plt.close(figure)
    write_comparison(output / "comparison.csv", rows)
    write_json(output / "comparison.json", report)
    return report


def run_clustering(data, output, artifacts):
    output.mkdir(parents=True, exist_ok=True)
    bookings, preprocessor, prepared, scoring_data, distances, pca, coordinates = prepare_segments(data)
    models = cluster_models()
    figure, axes = plt.subplots(1, len(models), figsize=(13, 4), layout="constrained")

    rows, searches = [], {}
    for index, (name, (factory, defaults, space)) in enumerate(models.items()):
        fit_data = prepared[:HIERARCHY_ROWS] if name == "agglomerative" else prepared
        baseline, best, estimator, labels, searches[name] = search_algorithm(
            name, factory, defaults, space, fit_data, scoring_data, distances
        )
        rows.append({"algorithm": name, "stage": "baseline", **baseline})
        rows.append({"algorithm": name, "stage": "optimized", **best})

        fit_bookings = bookings.iloc[:len(fit_data)]
        profiles = cluster_profiles(fit_bookings, labels)
        save_cluster_outputs(name, profiles, preprocessor, pca, estimator, fit_bookings, labels, output, artifacts)
        plot_projection_panel(axes[index], coordinates, labels, name, best)
        if name == "agglomerative":
            plot_dendrogram(fit_data, best, output)

    return write_cluster_report(figure, pca, scoring_data, rows, searches, output)

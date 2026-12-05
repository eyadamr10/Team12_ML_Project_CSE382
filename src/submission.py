from zipfile import ZIP_DEFLATED, ZipFile

from src.config import OUTPUTS, ROOT


def package_submission(milestone: int = 2):
    if milestone != 2:
        raise ValueError("This version packages Milestone 2. Use the archived Milestone 1 ZIP for that version.")

    results = [
        "eda/summary.json", "eda/distributions.png", "eda/columns.csv",
        "eda/categorical_counts.csv", "eda/numeric_summary.csv",
    ]
    results.extend(
        f"{task}/{file}"
        for task in ("regression", "classification")
        for file in ("comparison.csv", "comparison.json", "tuning.json", "holdout.png")
    )
    results.extend(
        f"clustering/{file}" for file in (
            "comparison.csv", "comparison.json", "kmeans_profiles.csv", "gmm_profiles.csv",
            "agglomerative_profiles.csv", "cluster_projection.png", "dendrogram.png",
        )
    )

    paths = [
        ROOT / name for name in (
            ".gitignore", "README.md", "main.py", "gui.py", "pyproject.toml", "uv.lock",
            "workload.md", "examples/booking.json", "docs/milestone2.md", "docs/demo.md",
        )
    ]
    paths.extend(sorted((ROOT / "src").rglob("*.py")))
    paths.extend(sorted((ROOT / "tests").rglob("*.py")))
    paths.extend(OUTPUTS / name for name in results)

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required submission file missing: {path.relative_to(ROOT)}")
    archive = ROOT / "dist" / "Team12_ML_Project_CSE382_Milestone2.zip"
    archive.parent.mkdir(exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as submission:
        for path in paths:
            submission.write(path, path.relative_to(ROOT))
    return archive

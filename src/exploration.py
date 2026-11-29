from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.storage import write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def analyze(data: pd.DataFrame, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    numeric = data.select_dtypes(include="number")
    columns = pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "missing": data.isna().sum(),
        "unique": data.nunique(),
        "minimum": data.min(numeric_only=True),
        "maximum": data.max(numeric_only=True),
        "mean": numeric.mean(),
        "median": numeric.median(),
        "skew": numeric.skew(),
    }).reindex(data.columns)
    columns.to_csv(output / "columns.csv", index_label="column")
    frequencies = [
        (column, value, count)
        for column in data.select_dtypes(exclude="number")
        for value, count in data[column].value_counts(dropna=False).items()
    ]
    pd.DataFrame(frequencies, columns=["column", "value", "count"]).to_csv(
        output / "categorical_counts.csv", index=False
    )
    numeric.describe(percentiles=[.01, .25, .5, .75, .95, .99]).T.to_csv(output / "numeric_summary.csv")

    party_size = data[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    nights = data["StaysInWeekendNights"] + data["StaysInWeekNights"]
    q1, q3 = data["ADR"].quantile([.25, .75])
    summary = {
        "rows": len(data),
        "columns": len(data.columns),
        "duplicate_rows_beyond_first": int(data.duplicated().sum()),
        "missing": data.isna().sum()[lambda counts: counts.gt(0)].astype(int).to_dict(),
        "zero_guest_bookings": int((party_size == 0).sum()),
        "zero_night_bookings": int((nights == 0).sum()),
        "zero_adr": int(data["ADR"].eq(0).sum()),
        "negative_adr": int(data["ADR"].lt(0).sum()),
        "adr_maximum": float(data["ADR"].max()),
        "adr_high_iqr_outliers": int(data["ADR"].gt(q3 + 1.5 * (q3 - q1)).sum()),
        "cancellation_rate": float(data["IsCanceled"].mean()),
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, column, title in zip(axes[0], ["ADR", "LeadTime"], ["Average daily rate", "Lead time (days)"]):
        values = data[column].dropna()
        ax.hist(values.clip(upper=values.quantile(.99)), bins=30, color="#28666e")
        ax.set_title(f"{title} (display capped at P99)")
        ax.set_ylabel("Bookings")
    counts = data["MarketSegment"].value_counts().sort_values()
    counts.plot.barh(ax=axes[1, 0], color="#28666e", title="Market segment")
    axes[1, 0].set_xlabel("Bookings")
    missing = data.isna().sum().loc[lambda counts: counts.gt(0)].sort_values()
    axes[1, 1].barh(missing.index, missing.values, color="#a55042")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_title("Missing values")
    axes[1, 1].set_xlabel("Bookings (log scale)")
    fig.savefig(output / "distributions.png", dpi=150)
    plt.close(fig)
    write_json(output / "summary.json", summary)
    return summary

# Team 12 · City Hotel booking demand

The Typer CLI and optional PySide6 desktop app explore H2, compare forecasting and segmentation models, and run live ADR and cancellation predictions from fitted pipelines.

- [GitHub repository](https://github.com/eyadamr10/Team12_ML_Project_CSE382)
- Milestone 1 SHA recorded in the original README: `4de721a`
- Base commit of this working copy: `c73484d7ed80b99f97b953b1414aafa820387eb1`
- Submitted Milestone 2 SHA: pending. This local version contains uncommitted changes.
- [Workload and file ownership](workload.md) · [Final report](docs/milestone2.md) · [Live demo](docs/demo.md)

## Setup and reproduction

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository or extracted ZIP root. uv selects Python 3.12 and installs the versions in `uv.lock`.

```bash
uv sync --locked
uv run python main.py analyze
uv run python main.py train --task all
uv run python main.py cluster
uv run python -m unittest discover -s tests -v
```

The first data-dependent command downloads and verifies the assignment's City Hotel H2 mirror if `data/H2.csv` is absent. You can also place the [original H2 mirror CSV](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv) there manually. The loader checks the 79,330 × 31 schema, arrival date range, and targets. Training and clustering write local artifacts to `artifacts/` and results to `outputs/`. Train either supervised task alone with `--task regression` or `--task classification`.

Regression training runs exact RBF support vector regression. All three regressors use the same seeded fitting sample of up to 8,000 H2 rows in each fold and for the final refit. Validation and holdout scoring use every row in their respective partitions.

## Inspect and predict

```bash
uv run python main.py analyze --saved
uv run python main.py evaluate --task all
uv run python main.py tune --task all
uv run python main.py cluster --saved
uv run python main.py predict --task all --booking examples/booking.json
uv run python main.py predict --task classification
```

With no `--booking` argument, the CLI prompts for a new booking. Enter the H2 fields shown in the [example booking](examples/booking.json). Leave an unknown field blank or omit its JSON key, and supply at least one known field. Use the full English month name and the original categorical labels. Unseen categories are accepted by the fitted encoder. Predictions are estimates at initial booking entry, based on historical records from one City Hotel.

`evaluate` shows the saved comparisons and selected models. `tune` displays the search spaces and best configurations. Open the CSV and JSON files in each results directory for every metric, confusion matrix, configuration and training time. `cluster --saved` shows the internal scores and points to the profiles and figures.

## Desktop app

Run the PySide6 desktop app independently of the CLI. Both use the same `outputs/` and `artifacts/` directories. The Qt extra installs on supported Windows, macOS, and Linux systems. [Qt desktop platform support](https://doc.qt.io/qtforpython-6/overviews/qtdoc-supported-platforms.html)

```bash
uv sync --locked --extra gui
uv run --extra gui python gui.py
```

| Tab | What you can do |
| --- | --- |
| Booking | Enter booking fields, use the example, or open a booking JSON. Predict ADR, cancellation, or both from saved models. See the selected models and holdout scores. |
| Dataset | Run H2 analysis or reload the saved summary, tables, and distribution figure. |
| Models | Select ADR or cancellation. Train and tune the models, or reload the saved comparisons, search trials, reduction results, and holdout figures. |
| Clustering | Run clustering or reload the saved comparisons, parameter search, profiles, PCA projection, and dendrogram. |

On a fresh copy, use **Train selected task** on the Models tab for each outcome you want to predict. Run dataset analysis and clustering from their own tabs. Progress and errors appear at the bottom of the window.

Run the test suite with the desktop dependencies using `uv run --extra gui python -m unittest discover -s tests -v`. For a headless run, set `QT_QPA_PLATFORM=offscreen`.

## Create the Milestone 2 ZIP

```bash
uv run python main.py package --milestone 2
```

The ZIP appears under `dist/` and contains the final source, report, results, and demo guide. It excludes the H2 CSV, virtual environment, and fitted pipelines. Keep the locally trained artifacts available for the discussion. The Milestone 2 package is a working-copy snapshot until the team publishes a corresponding revision and records its SHA.

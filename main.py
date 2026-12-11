import json
from enum import Enum
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from threadpoolctl import threadpool_limits

from src.booking_data import load_h2
from src.clustering import run_clustering
from src.config import ARTIFACTS, OUTPUTS, TASKS
from src.exploration import analyze as explore
from src.inference import booking_frame, load_booking, load_model, predict_booking
from src.preprocessing import BOOKING_FEATURES
from src.storage import read_json
from src.submission import package_submission
from src.supervised import run_supervised

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Explore and model City Hotel bookings.")
console = Console()


class Task(str, Enum):
    all = "all"
    regression = "regression"
    classification = "classification"


def selected_tasks(task):
    return TASKS if task == Task.all else (task.value,)


def print_supervised(report):
    task = report["task"]
    metrics = ("mae", "rmse", "r2") if task == "regression" else ("f1", "roc_auc", "accuracy")
    labels = {"mae": "MAE", "rmse": "RMSE", "r2": "R²", "f1": "F1", "roc_auc": "AUC", "accuracy": "Acc."}
    display_names = {"svr": "RBF SVR", "logistic_regression": "Logistic reg."}
    table = Table(title=task.capitalize())
    for column in ("Model", "Stage", "Features"):
        table.add_column(column, overflow="fold")
    for metric in metrics:
        table.add_column(f"CV {labels[metric]}")
    selection_metric = report["selection_metric"]
    table.add_column(f"Test {labels[selection_metric]}")
    for row in report["runs"]:
        name = display_names.get(row["model"], row["model"].replace("_", " ").capitalize())
        cells = [name, row["stage"], row["representation"]]
        cells.extend(f"{row['cv'][metric]['mean']:.4f}" for metric in metrics)
        cells.append(f"{row['test'][selection_metric]:.4f}")
        table.add_row(*cells)
    console.print(table)
    fit_rows = report.get("development_refit_rows", report["development_rows"])
    if fit_rows < report["development_rows"]:
        typer.echo(f"Fitting sample: {fit_rows:,} bookings per fold and refit. Validation and holdout are scored in full.")
    best = report["selected"]
    typer.echo(f"Selected by CV {selection_metric}: {best['model']} ({best['stage']}, {best['representation']})")
    scores = ", ".join(f"{key}={value:.4f}" for key, value in best["test"].items() if key != "confusion_matrix")
    typer.echo(f"Selected holdout scores: {scores}")
    if task == "classification":
        typer.echo(f"Selected test confusion matrix [0, 1]: {best['test']['confusion_matrix']}")


def print_clusters(report):
    table = Table(title=f"Clustering on a common {report['scoring_rows']:,}-booking scoring sample")
    for column in ("Algorithm", "Stage", "Clusters", "Fit rows", "Silhouette", "DB index"):
        table.add_column(column)
    for row in report["runs"]:
        scores = [f"{row[key]:.4f}" if row[key] is not None else "n/a" for key in ("silhouette", "davies_bouldin")]
        table.add_row(row["algorithm"], row["stage"], str(row["clusters"]), str(row["fit_rows"]), *scores)
    console.print(table)


@app.command()
def analyze(saved: bool = typer.Option(False, help="Read the last saved analysis.")):
    """View H2 dataset information, summary statistics, and plot locations."""
    output = OUTPUTS / "eda"
    if saved:
        summary = read_json(output / "summary.json")
    else:
        summary = explore(load_h2(), output)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"Column summaries, category counts and plots: {output}")


@app.command()
def train(task: Task = typer.Option(Task.all, help="Supervised task to train.")):
    """Compare baselines and tuned models, evaluate them, and save the selected pipelines."""
    data = load_h2()
    for name in selected_tasks(task):
        typer.echo(f"Training {name}...")
        print_supervised(run_supervised(data, name, OUTPUTS / name, ARTIFACTS))
        typer.echo(f"Selected pipeline: {ARTIFACTS / (name + '.joblib')}")


@app.command()
def evaluate(task: Task = typer.Option(Task.all, help="Supervised task to inspect.")):
    """View saved model comparisons and the selected model's test results."""
    for name in selected_tasks(task):
        print_supervised(read_json(OUTPUTS / name / "comparison.json"))
        typer.echo(f"Full metrics, configurations and timings: {OUTPUTS / name}")


@app.command()
def tune(task: Task = typer.Option(Task.all, help="Supervised task to inspect.")):
    """View saved search spaces and best parameters. The train command runs the searches."""
    for name in selected_tasks(task):
        report = read_json(OUTPUTS / name / "tuning.json")
        typer.echo(f"{name} optimization metric: {report['metric']}")
        for model, result in report["models"].items():
            typer.echo(f"{model}: {result['best_cv_score']:.4f}")
            typer.echo(f"  Search space: {json.dumps(result['space'])}")
            typer.echo(f"  Best parameters: {json.dumps({key: result['best_params'][key] for key in result['space']})}")
        typer.echo(f"All trials: {OUTPUTS / name / 'tuning.json'}")


@app.command()
def cluster(saved: bool = typer.Option(False, help="Read the last saved clustering analysis.")):
    """Run or view clustering comparisons, search, profiles, and figures."""
    output = OUTPUTS / "clustering"
    report = read_json(output / "comparison.json") if saved else run_clustering(load_h2(), output, ARTIFACTS)
    print_clusters(report)
    for name, result in report["searches"].items():
        typer.echo(f"{name} best parameters: {json.dumps(result['best_params'])}")
    typer.echo(f"All trials, segment profiles, and figures: {output}")


@app.command()
def predict(
    task: Task = typer.Option(Task.all, help="Booking outcome to predict."),
    booking: Path | None = typer.Option(None, help="A JSON object of H2 booking fields. Omit to type them in."),
):
    """Predict ADR, cancellation risk, or both from saved models."""
    bundles = {name: load_model(ARTIFACTS, name) for name in selected_tasks(task)}
    if booking is None:
        typer.echo("Enter booking information. Press Enter to skip any unknown field.")
        values = {field: typer.prompt(field, default="", show_default=False) for field in BOOKING_FEATURES}
    else:
        values = load_booking(booking)
    features = booking_frame(values)
    results = {name: predict_booking(bundle, features, name) for name, bundle in bundles.items()}
    typer.echo(json.dumps(results, indent=2))


@app.command(name="package")
def package(milestone: int = typer.Option(2, help="Submission milestone (2).")):
    """Create the Milestone 2 ZIP with source, report, figures, and results."""
    typer.echo(package_submission(milestone))


if __name__ == "__main__":
    try:
        with threadpool_limits(limits=2):
            app()
    except (OSError, ValueError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise SystemExit(1) from None

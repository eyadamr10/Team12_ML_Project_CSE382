from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from src.exploration import plt


def plot_evaluation(model, x_test, y_test, task, output):
    prediction = model.predict(x_test)
    if task == "regression":
        fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
        cap = float(y_test.quantile(.99))
        show = y_test <= cap
        points = ax.hexbin(y_test[show], prediction[show], gridsize=45, bins="log", mincnt=1, cmap="viridis")
        ax.plot([0, cap], [0, cap], color="#b75032", linewidth=1.2, linestyle="--")
        ax.set(title="Holdout ADR predictions (actual ADR through P99)", xlabel="Actual ADR", ylabel="Predicted ADR")
        fig.colorbar(points, ax=ax, label="Bookings per bin")
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        ConfusionMatrixDisplay.from_predictions(y_test, prediction, labels=[0, 1], ax=left, colorbar=False)
        left.set_title("Holdout confusion matrix")
        RocCurveDisplay.from_predictions(y_test, model.predict_proba(x_test)[:, 1], ax=right, name="Selected model")
        right.plot([0, 1], [0, 1], color="gray", linewidth=1, linestyle="--")
        right.set_title("Holdout ROC curve")
    fig.savefig(output, dpi=150)
    plt.close(fig)

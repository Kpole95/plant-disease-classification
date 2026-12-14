"""Training-history collection and diagnostic plots."""

from collections import defaultdict
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
from matplotlib.figure import Figure

CURVE_METRICS = {
    "loss": ("train_loss_epoch", "val_loss"),
    "accuracy": ("train_acc", "val_acc"),
    "f1_macro": ("train_f1", "val_f1"),
}


class MetricHistory(pl.Callback):
    """Stores epoch-level train and validation metrics for plotting."""

    def __init__(self):
        self.history: dict[str, list[float]] = defaultdict(list)

    def on_train_epoch_end(self, trainer, pl_module):
        for metric_names in CURVE_METRICS.values():
            for metric_name in metric_names:
                value = trainer.callback_metrics.get(metric_name)
                if value is not None:
                    self.history[metric_name].append(float(value))


def plot_curve(
    history: dict[str, list[float]],
    title: str,
    metric_names: tuple[str, str],
    output_path: Path,
    figsize: tuple[float, float],
    dpi: int,
) -> Path:
    """Plot one train/validation metric pair against epochs."""
    figure = Figure(figsize=figsize)
    axis = figure.subplots()
    for metric_name in metric_names:
        values = history.get(metric_name, [])
        epochs = np.arange(1, len(values) + 1)
        axis.plot(epochs, values, marker="o", label=metric_name)
    axis.set_title(title)
    axis.set_xlabel("epoch")
    axis.set_ylabel(title)
    axis.legend()
    axis.grid(visible=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi)
    return output_path


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
    figsize: tuple[float, float],
    dpi: int,
) -> Path:
    """Plot the test-set confusion matrix with readable class labels."""
    short_names = [name.split("___")[-1] for name in class_names]
    figure = Figure(figsize=figsize)
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(short_names)), short_names, rotation="vertical")
    axis.set_yticks(range(len(short_names)), short_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            axis.text(column_index, row_index, int(count), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi)
    return output_path


def save_training_plots(
    history: dict[str, list[float]],
    confusion: np.ndarray,
    class_names: list[str],
    plots_dir: Path,
    figsize: tuple[float, float],
    confusion_figsize: tuple[float, float],
    dpi: int,
) -> list[Path]:
    """Write all training plots to the plots directory and return their paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_curve(
            history, title, metric_names, plots_dir / f"{title}_curve.png", figsize, dpi
        )
        for title, metric_names in CURVE_METRICS.items()
    ]
    paths.append(
        plot_confusion_matrix(
            confusion,
            class_names,
            plots_dir / "confusion_matrix.png",
            confusion_figsize,
            dpi,
        )
    )
    return paths

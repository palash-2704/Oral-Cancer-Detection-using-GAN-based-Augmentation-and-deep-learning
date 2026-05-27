"""Evaluation metrics and plotting utilities."""

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Compute classification accuracy."""
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    return float((y_true == y_pred).mean()) if y_true.size else 0.0


def precision(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Compute binary precision."""
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    true_positive = np.logical_and(y_true == 1, y_pred == 1).sum()
    false_positive = np.logical_and(y_true == 0, y_pred == 1).sum()
    denominator = true_positive + false_positive
    return float(true_positive / denominator) if denominator else 0.0


def recall(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Compute binary recall."""
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    true_positive = np.logical_and(y_true == 1, y_pred == 1).sum()
    false_negative = np.logical_and(y_true == 1, y_pred == 0).sum()
    denominator = true_positive + false_negative
    return float(true_positive / denominator) if denominator else 0.0


def f1_score(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Compute binary F1 score."""
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    denominator = prec + rec
    return float(2 * prec * rec / denominator) if denominator else 0.0


def plot_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    class_names: Iterable[str] = ("Normal", "Cancer"),
    save_path: str | None = None,
) -> np.ndarray:
    """Plot and optionally save a row-normalized confusion matrix in percentages."""
    y_true = list(y_true)
    y_pred = list(y_pred)
    labels = list(class_names)
    matrix = confusion_matrix(y_true, y_pred)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        matrix.astype(float),
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    ) * 100.0

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(normalized_matrix, cmap="Blues", vmin=0, vmax=100)
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix (%)",
    )

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(
                col_index,
                row_index,
                f"{normalized_matrix[row_index, col_index]:.1f}%",
                ha="center",
                va="center",
                color="black",
            )

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    plt.close(fig)
    return matrix

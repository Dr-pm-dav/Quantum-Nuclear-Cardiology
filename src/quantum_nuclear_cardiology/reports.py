from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .quantum_kernel import KernelPrediction


def write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_feature_csv(path: str | Path, study_ids: tuple[str, ...], labels: tuple[str, ...], feature_names: tuple[str, ...], matrix: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("study_id", "research_label", *feature_names))
        for study_id, label, row in zip(study_ids, labels, matrix):
            writer.writerow((study_id, label, *[f"{value:.6f}" for value in row]))


def write_predictions_csv(path: str | Path, predictions: list[KernelPrediction]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["study_id", "actual_label", "predicted_label", "confidence", "nearest_neighbors"])
        writer.writeheader()
        for pred in predictions:
            writer.writerow(
                {
                    "study_id": pred.study_id,
                    "actual_label": pred.actual_label,
                    "predicted_label": pred.predicted_label,
                    "confidence": f"{pred.confidence:.3f}",
                    "nearest_neighbors": ", ".join(pred.nearest_neighbors),
                }
            )


def plot_kernel_heatmap(path: str | Path, study_ids: tuple[str, ...], kernel: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(kernel, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Quantum kernel similarity between MPI studies")
    ax.set_xticks(range(len(study_ids)))
    ax.set_xticklabels(study_ids, rotation=90, fontsize=7)
    ax.set_yticks(range(len(study_ids)))
    ax.set_yticklabels(study_ids, fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Kernel similarity")
    fig.tight_layout()
    fig.savefig(target, dpi=170)
    plt.close(fig)


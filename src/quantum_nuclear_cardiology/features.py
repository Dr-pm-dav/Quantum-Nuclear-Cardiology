from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np

from .radiotracer import get_tracer, uptake_ratio


REGIONS = ("anterior", "septal", "inferior", "lateral", "apical")


@dataclass(frozen=True)
class StudyFeatureSet:
    study_ids: tuple[str, ...]
    labels: tuple[str, ...]
    feature_names: tuple[str, ...]
    matrix: np.ndarray
    raw_rows: tuple[dict[str, str], ...]


def load_studies(path: str | Path) -> tuple[dict[str, str], ...]:
    rows = tuple(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError(f"No studies found in {path}")
    return rows


def build_feature_set(path: str | Path) -> StudyFeatureSet:
    rows = load_studies(path)
    feature_names = tuple(f"{region}_stress_rest_ratio" for region in REGIONS) + (
        "min_regional_ratio",
        "ratio_spread",
        "stress_total_decay_corrected",
        "rest_total_decay_corrected",
    )

    matrix = []
    labels = []
    study_ids = []
    for row in rows:
        features = extract_features(row)
        matrix.append([features[name] for name in feature_names])
        labels.append(row["research_label"])
        study_ids.append(row["study_id"])

    return StudyFeatureSet(tuple(study_ids), tuple(labels), feature_names, np.array(matrix, dtype=float), rows)


def extract_features(row: dict[str, str]) -> dict[str, float]:
    tracer = get_tracer(row["tracer"])
    injected_activity = float(row["injected_activity_mbq"])
    rest_delay = float(row["rest_delay_min"])
    stress_delay = float(row["stress_delay_min"])

    ratios: dict[str, float] = {}
    rest_total = 0.0
    stress_total = 0.0
    for region in REGIONS:
        rest_corrected = tracer.decay_correct_count_rate(float(row[f"rest_{region}"]), injected_activity, rest_delay)
        stress_corrected = tracer.decay_correct_count_rate(float(row[f"stress_{region}"]), injected_activity, stress_delay)
        ratios[f"{region}_stress_rest_ratio"] = uptake_ratio(stress_corrected, rest_corrected)
        rest_total += rest_corrected
        stress_total += stress_corrected

    regional_values = list(ratios.values())
    ratios["min_regional_ratio"] = float(min(regional_values))
    ratios["ratio_spread"] = float(max(regional_values) - min(regional_values))
    ratios["stress_total_decay_corrected"] = float(stress_total)
    ratios["rest_total_decay_corrected"] = float(rest_total)
    return ratios


def standardize_features(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    safe_stds = np.where(stds == 0.0, 1.0, stds)
    return (matrix - means) / safe_stds, means, safe_stds


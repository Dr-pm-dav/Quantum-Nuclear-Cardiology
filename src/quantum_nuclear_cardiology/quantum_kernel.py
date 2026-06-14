from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


@dataclass(frozen=True)
class KernelPrediction:
    study_id: str
    actual_label: str
    predicted_label: str
    confidence: float
    nearest_neighbors: tuple[str, ...]


def scale_to_angles(features: np.ndarray) -> np.ndarray:
    minimum = features.min(axis=0)
    maximum = features.max(axis=0)
    span = np.where(maximum - minimum == 0.0, 1.0, maximum - minimum)
    return np.pi * (features - minimum) / span


def build_feature_map(angles: np.ndarray) -> QuantumCircuit:
    n_qubits = int(angles.shape[0])
    circuit = QuantumCircuit(n_qubits, name="mpi_feature_map")
    circuit.h(range(n_qubits))
    for qubit, angle in enumerate(angles):
        circuit.rz(float(angle), qubit)
        circuit.rx(float(angle / 2.0), qubit)

    for left in range(n_qubits - 1):
        circuit.cx(left, left + 1)
        circuit.rz(float((angles[left] * angles[left + 1]) / np.pi), left + 1)
        circuit.cx(left, left + 1)
    return circuit


def statevectors_from_features(angles: np.ndarray) -> list[Statevector]:
    return [Statevector.from_instruction(build_feature_map(row)) for row in angles]


def quantum_kernel_matrix(angles: np.ndarray) -> np.ndarray:
    states = statevectors_from_features(angles)
    n_samples = len(states)
    kernel = np.eye(n_samples, dtype=float)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            similarity = abs(states[i].inner(states[j])) ** 2
            kernel[i, j] = float(similarity)
            kernel[j, i] = float(similarity)
    return kernel


def leave_one_out_kernel_knn(
    study_ids: tuple[str, ...],
    labels: tuple[str, ...],
    kernel: np.ndarray,
    k: int = 3,
) -> list[KernelPrediction]:
    if k <= 0:
        raise ValueError("k must be positive.")

    predictions: list[KernelPrediction] = []
    for test_index, study_id in enumerate(study_ids):
        similarities = kernel[test_index].copy()
        similarities[test_index] = -np.inf
        neighbor_indices = tuple(np.argsort(similarities)[-k:][::-1])
        votes = Counter(labels[index] for index in neighbor_indices)
        predicted_label, vote_count = votes.most_common(1)[0]
        confidence = vote_count / k
        predictions.append(
            KernelPrediction(
                study_id=study_id,
                actual_label=labels[test_index],
                predicted_label=predicted_label,
                confidence=float(confidence),
                nearest_neighbors=tuple(study_ids[index] for index in neighbor_indices),
            )
        )
    return predictions


def accuracy(predictions: list[KernelPrediction]) -> float:
    if not predictions:
        raise ValueError("No predictions supplied.")
    correct = sum(pred.actual_label == pred.predicted_label for pred in predictions)
    return float(correct / len(predictions))


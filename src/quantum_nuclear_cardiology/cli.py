from __future__ import annotations

import argparse
from pathlib import Path

from .features import build_feature_set, standardize_features
from .quantum_kernel import accuracy, leave_one_out_kernel_knn, quantum_kernel_matrix, scale_to_angles
from .reports import plot_kernel_heatmap, write_feature_csv, write_json, write_predictions_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a Qiskit quantum-kernel demo for nuclear cardiac SPECT MPI data.")
    parser.add_argument("--studies", default="data/synthetic_mpi_studies.csv", help="CSV of de-identified or synthetic MPI studies.")
    parser.add_argument("--neighbors", type=int, default=3, help="k for leave-one-out kernel k-NN.")
    parser.add_argument("--out", default="artifacts", help="Output directory for generated reports.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    feature_set = build_feature_set(args.studies)
    standardized, means, stds = standardize_features(feature_set.matrix)
    angles = scale_to_angles(standardized)
    kernel = quantum_kernel_matrix(angles)
    predictions = leave_one_out_kernel_knn(feature_set.study_ids, feature_set.labels, kernel, k=args.neighbors)
    score = accuracy(predictions)

    out_dir = Path(args.out)
    write_feature_csv(out_dir / "decay_corrected_features.csv", feature_set.study_ids, feature_set.labels, feature_set.feature_names, feature_set.matrix)
    write_predictions_csv(out_dir / "quantum_kernel_predictions.csv", predictions)
    plot_kernel_heatmap(out_dir / "quantum_kernel_heatmap.png", feature_set.study_ids, kernel)
    write_json(
        out_dir / "summary.json",
        {
            "project": "Quantum Nuclear Cardiology",
            "mode": "educational research demo; not for diagnosis",
            "studies": len(feature_set.study_ids),
            "features": feature_set.feature_names,
            "neighbors": args.neighbors,
            "leave_one_out_accuracy": score,
            "class_counts": {label: feature_set.labels.count(label) for label in sorted(set(feature_set.labels))},
            "standardization": {
                "means": means.tolist(),
                "stds": stds.tolist(),
            },
        },
    )

    print(f"Wrote reports to {out_dir.resolve()}")
    print(f"Leave-one-out quantum-kernel accuracy: {score:.3f}")
    print("Educational research demo only; not a diagnostic medical device.")


if __name__ == "__main__":
    main()


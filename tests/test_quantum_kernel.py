import numpy as np

from quantum_nuclear_cardiology.quantum_kernel import accuracy, leave_one_out_kernel_knn, quantum_kernel_matrix, scale_to_angles


def test_quantum_kernel_is_symmetric_with_unit_diagonal():
    features = np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]])
    angles = scale_to_angles(features)
    kernel = quantum_kernel_matrix(angles)

    assert np.allclose(kernel, kernel.T)
    assert np.allclose(np.diag(kernel), 1.0)


def test_leave_one_out_predictions_are_well_formed():
    study_ids = ("A", "B", "C")
    labels = ("normal", "normal", "defect")
    kernel = np.array(
        [
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ]
    )

    predictions = leave_one_out_kernel_knn(study_ids, labels, kernel, k=1)

    assert len(predictions) == 3
    assert 0.0 <= accuracy(predictions) <= 1.0


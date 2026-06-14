from pathlib import Path

from quantum_nuclear_cardiology.features import REGIONS, build_feature_set, extract_features


DATA = Path("data/synthetic_mpi_studies.csv")


def test_feature_set_shape_matches_regions_and_derived_features():
    feature_set = build_feature_set(DATA)

    assert feature_set.matrix.shape[0] == 16
    assert feature_set.matrix.shape[1] == len(REGIONS) + 4


def test_reversible_defect_has_lower_min_ratio_than_normal_example():
    rows = {row["study_id"]: row for row in build_feature_set(DATA).raw_rows}
    normal = extract_features(rows["MPI001"])
    defect = extract_features(rows["MPI002"])

    assert defect["min_regional_ratio"] < normal["min_regional_ratio"]


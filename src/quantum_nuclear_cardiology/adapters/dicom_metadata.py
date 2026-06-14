from __future__ import annotations

from pathlib import Path
from typing import Any


def read_radiopharmaceutical_metadata(path: str | Path) -> dict[str, Any]:
    """Read common DICOM nuclear medicine radiopharmaceutical fields.

    This optional helper avoids bundling patient imaging data. Use it on local,
    de-identified studies only.
    """

    import pydicom

    dataset = pydicom.dcmread(str(path), stop_before_pixels=True)
    sequence = getattr(dataset, "RadiopharmaceuticalInformationSequence", None)
    if not sequence:
        return {}

    item = sequence[0]
    return {
        "radiopharmaceutical": getattr(item, "Radiopharmaceutical", None),
        "radionuclide_total_dose_bq": getattr(item, "RadionuclideTotalDose", None),
        "radionuclide_half_life_seconds": getattr(item, "RadionuclideHalfLife", None),
        "radiopharmaceutical_start_time": getattr(item, "RadiopharmaceuticalStartTime", None),
    }


# Quantum Nuclear Cardiology

An educational quantum-computing project for **radioactive data** and **diagnostic nuclear cardiac imaging**. It combines radiotracer decay correction, SPECT myocardial perfusion imaging features, and a Qiskit quantum-kernel classifier.

This is a portfolio/research demo, not clinical software. It does not diagnose disease and must not be used for patient care.

## What The Project Does

- Loads synthetic nuclear cardiology study records.
- Uses radionuclide half-life to decay-correct rest and stress SPECT counts.
- Builds regional stress/rest uptake-ratio features across anterior, septal, inferior, lateral, and apical territories.
- Encodes those features into a Qiskit feature-map circuit.
- Computes a quantum kernel from statevector overlaps.
- Runs leave-one-out kernel k-NN to classify synthetic labels: `normal` vs `reversible_defect`.
- Writes CSV, JSON, and PNG artifacts for a portfolio demo.

## Why It Is Portfolio-Worthy

This project touches three domains at once:

- **Nuclear medicine physics:** activity decay, radiotracer metadata, and count normalization.
- **Cardiac imaging:** SPECT myocardial perfusion rest/stress feature engineering.
- **Quantum machine learning:** feature maps, quantum kernels, and similarity-based classification.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m quantum_nuclear_cardiology.cli
pytest
```

Generated reports appear in `artifacts/`:

- `decay_corrected_features.csv`
- `quantum_kernel_predictions.csv`
- `quantum_kernel_heatmap.png`
- `summary.json`

## Data

The bundled file [data/synthetic_mpi_studies.csv](data/synthetic_mpi_studies.csv) is synthetic and contains no patient data. Each record includes:

- tracer name
- injected activity in MBq
- rest and stress imaging delays
- regional rest/stress SPECT counts
- a research-only label

## Optional DICOM Metadata Adapter

The optional adapter in `src/quantum_nuclear_cardiology/adapters/dicom_metadata.py` reads common radiopharmaceutical metadata fields from local DICOM files when `pydicom` is installed:

```powershell
python -m pip install -e ".[dicom,dev]"
```

Use this only with properly de-identified studies. DICOM metadata can contain protected health information.

## Technical Notes

The quantum kernel is:

```text
K(x, y) = |<phi(x)|phi(y)>|^2
```

where `phi` is a Qiskit circuit that encodes decay-corrected imaging features as rotations plus nearest-neighbor entangling phases. This keeps the demo runnable on a laptop while still using a real quantum-circuit representation.

## Medical Scope

This project is not FDA-cleared, not clinically validated, and not intended for clinical decision support. The bundled labels are synthetic and exist only to show a machine-learning workflow.

## Source Notes

- IBM Quantum Qiskit installation guide: https://quantum.cloud.ibm.com/docs/guides/install-qiskit
- IBM Quantum Qiskit overview: https://quantum.cloud.ibm.com/docs/en/guides/tools-intro
- IAEA SPECT myocardial perfusion imaging guidance: https://www.iaea.org/publications/11076/nuclear-cardiology-guidance-on-the-implementation-of-spect-myocardial-perfusion-imaging
- DICOM NM Isotope Module, including Radiopharmaceutical Information Sequence: https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.8.4.10.html


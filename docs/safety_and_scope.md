# Safety And Scope

This project is a portfolio and research demonstration. It is not a medical device, not validated for clinical decision support, and not intended to diagnose coronary artery disease or any other condition.

## Data boundary

The bundled CSV is synthetic. It contains plausible-looking fields for SPECT myocardial perfusion imaging workflows, but it is not patient data.

For real-world use, only ingest properly de-identified data under an approved governance process. DICOM files can contain protected health information in metadata, so the optional DICOM helper reads metadata only and does not include patient images.

## Model boundary

The quantum-kernel classifier demonstrates a technical workflow:

- radiotracer decay correction
- regional rest/stress count normalization
- feature-map circuit construction in Qiskit
- kernel similarity calculation
- leave-one-out model evaluation

It should be evaluated only as a machine-learning experiment.

## Strong portfolio language

> I built an educational nuclear cardiology pipeline that uses radioactive decay correction and SPECT myocardial perfusion features, then maps those features into a Qiskit quantum kernel for classification experiments. The project is deliberately non-diagnostic and includes synthetic data plus a DICOM metadata adapter for future de-identified studies.


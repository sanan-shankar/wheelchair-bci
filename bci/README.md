# EEGMMIDB Classical BCI (Subject-Independent)

Classical EEG motor imagery pipeline for PhysioNet EEG Motor Movement/Imagery (EEGMMIDB / `eegbci`) using MNE + scikit-learn.

Features:
- Strict subject-level split (default 100 train / 9 held-out test)
- Hierarchical classifier: Stage A (`REST` vs `ACTIVE`) + Stage B (4-class active)
- Two model families: `CSP+LDA` and `FBCSP + {LDA, LinearSVM}`
- Audits for label mapping, run completeness, channel cleaning, and epoch shape consistency (`n_times=561`)
- Visuals: PSD, ERD topomaps, CSP pattern topomaps

## Setup

```bash
python -m pip install -r requirements.txt
```

## Quick Commands

```bash
python -m scripts.audit_data --subjects S001 S002 S003 --data-root /Users/sanan/Desktop/ML/my-ml1/files
python -m scripts.train_classical --config configs/smoke_3subjects.yaml
python -m scripts.train_classical --config configs/classical.yaml
python -m scripts.evaluate --model-path outputs/<run_id>/model.joblib
python -m pytest -q tests
```

## Notes

- Data files under `/Users/sanan/Desktop/ML/my-ml1/files` are read-only inputs and are never modified.
- The project is CPU-only and uses only local files.
- If Matplotlib warns about cache permissions, scripts set `MPLCONFIGDIR` to a writable folder in `outputs/`.


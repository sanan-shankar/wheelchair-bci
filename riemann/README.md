# EEGMMIDB Riemannian Decoding (CPU, macOS)

Hierarchical covariance-based Riemannian EEG decoding for EEGMMIDB using subject-independent evaluation:

- Stage A: `REST` vs `ACTIVE`
- Stage B: 4-class active decoding (`LEFT`, `RIGHT`, `FISTS`, `FEET`)
- End-to-end 5-class metrics on 9 held-out subjects

## Data / Assumptions

- Data root (default): `/Users/sanan/Desktop/ML/my-ml1/files`
- Subjects: `S001..S109`
- Runs: 14 EDF per subject
- `sfreq=160 Hz`
- Annotations: `T0/T1/T2`
- Baseline runs: `R01,R02`
- Executed runs: `R03,05,07,09,11,13`
- Imagined runs: `R04,06,08,10,12,14`

## Install (inside sanenv)

```bash
/Users/sanan/Desktop/ML/my-ml1/sanenv/bin/pip install -r requirements.txt
```

## Run

```bash
/Users/sanan/Desktop/ML/my-ml1/sanenv/bin/python -m scripts.audit_data --subjects S001 S002 S003 --data-root /Users/sanan/Desktop/ML/my-ml1/files
/Users/sanan/Desktop/ML/my-ml1/sanenv/bin/python -m scripts.train_riemann --config configs/riemann.yaml
/Users/sanan/Desktop/ML/my-ml1/sanenv/bin/python -m scripts.evaluate --model-path outputs/<run_dir>/model.joblib
```

## Outputs

Training creates `outputs/<timestamp>_<hash>/` with:

- `model.joblib`
- `config_resolved.yaml`
- `split.json`
- `metrics.json`, `metrics.csv`
- confusion matrices (`confusions/*.png`)
- plots (`plots/*.png`)
- `predictions_test.csv`

## Pain Points Addressed

1. Channel name cleaning (`Fc5.` / `C5..`) -> strip dots + uppercase + duplicate check.
2. Baseline/task epoch mismatch -> baseline windows sliced to exact `561` samples.
3. LR/FF label mapping correctness -> centralized run/event mapping + unit tests.
4. Subject leakage prevention -> subject-level split + overlap assertions.
5. REST imbalance -> keep all baseline; balanced metrics + class-weighted logreg.
6. Covariance stability -> shrinkage + SPD fix (`eps*I`) when needed.
7. Filter-bank tradeoffs -> TS-concat default, per-band MDM fusion selectable.
8. Reproducibility -> seeds, saved split, saved config, version metadata, hashed outputs.
9. CPU speed -> cached epochs/covs and compact motor-channel default.
10. Error clarity -> per-file context-rich exceptions and strict assertions.

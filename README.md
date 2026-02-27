# wheelchair-bci

EEG motor imagery decoding for a brain-controlled wheelchair.
PhysioNet EEGMMIDB, 109 subjects, **subject-independent** evaluation.

Five classes: `REST`, `LEFT`, `RIGHT`, `FISTS`, `FEET`.

## Where things are

```
prototype/   first attempt. kept because the way it failed is the whole story
riemann/     covariance -> tangent space -> logistic regression
bci/         CSP / FBCSP + LDA, the classical baseline
cnn/         PyTorch, EEGNet and friends
docs/        pitch, dataset notes, post-mortem, plan, lab notes
```

Read [docs/postmortem.md](docs/postmortem.md) first if you want to know why there
are three pipelines instead of one, and [docs/plan.md](docs/plan.md) for the
architecture they all share.

## The shared architecture

Every pipeline decodes in two stages, because a flat 5-class classifier on this
data collapses to predicting REST:

```
Stage A: REST vs ACTIVE   ->  REST   -> done
                          ->  ACTIVE -> Stage B: LEFT / RIGHT / FISTS / FEET
```

## Rules that apply everywhere

- splits are by **subject**, never by trial, and the overlap check is an assertion
- balanced accuracy and macro-F1, never bare accuracy
- executed and imagined runs are always scored separately
- label mapping is run-type aware and unit tested in every pipeline

## Running things

```bash
python -m pip install -r requirements.txt

cd riemann && python -m scripts.train_riemann --config configs/riemann.yaml
cd bci     && python -m scripts.train_classical --config configs/classical.yaml
cd cnn     && python -m scripts.train_cnn --config configs/eegnet.yaml
```

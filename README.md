# wheelchair-bci

**Subject-independent EEG motor imagery decoding for a brain-controlled wheelchair.**

A user imagines squeezing their left fist and the chair turns left. No surgery,
no calibration session, no eye tracker — just 64 scalp electrodes and a decoder
that has never seen this person before.

Three independent decoding pipelines — Riemannian geometry, classical filter-bank
CSP, and deep learning — built against one shared data contract, one shared
subject-level split, and one shared evaluation harness, so that the comparison
between them actually means something.

**Best result: 0.6785 balanced accuracy on 5 classes, on nine held-out subjects.**
Chance is 0.20.

---

## Contents

- [The problem, and why the obvious approach fails](#the-problem-and-why-the-obvious-approach-fails)
- [The dataset, and the traps in it](#the-dataset-and-the-traps-in-it)
- [The key idea: decode in two stages](#the-key-idea-decode-in-two-stages)
- [Three pipelines](#three-pipelines)
- [Results](#results)
- [What actually moved the needle](#what-actually-moved-the-needle)
- [Methodology and leakage control](#methodology-and-leakage-control)
- [Repository layout](#repository-layout)
- [Running it](#running-it)
- [What did not work](#what-did-not-work)
- [Open problems](#open-problems)

---

## The problem, and why the obvious approach fails

People with late-stage ALS, high cervical spinal cord injuries, or locked-in
syndrome frequently retain intact motor *intention* while losing every channel
they could act on it through. Sip-and-puff controls and head switches need
residual movement. Eye trackers consume the visual channel you would rather be
using to look where you are going.

Motor imagery BCI sidesteps all of that. The user imagines a movement,
sensorimotor rhythms over the contralateral motor cortex desynchronise, and a
decoder turns that into a command.

Two things make it hard, and this project is largely about the second one.

**It has to work on a stranger.** Almost every published EEGMMIDB result is
within-subject: train on subject 12, test on held-out trials from subject 12.
That is a substantially easier problem, and it does not describe a product.
Nobody is going to record an hour of calibration data before they are allowed to
leave the room. Every number in this repository is from subjects whose data was
never seen during training — the split is at the person level and the overlap
check is an assertion, not a comment.

**Most of the time the user is not commanding anything.** REST is 50–60% of the
data, and it is also the most safety-critical class: a chair that moves when the
user was only thinking is worse than a chair that occasionally misses a command.
A flat 5-class classifier trained on this data does not learn motor imagery. It
learns to say REST, scores ~55% "accuracy", and looks fine until you print the
confusion matrix.

That is not a hypothetical. It is exactly what happened first
([docs/postmortem.md](docs/postmortem.md)):

```
Got 4517 / 9014 correct of val set (50.11)
Class 0 (REST)  Accuracy: 98.24%
Class 1         Accuracy:  1.43%
Class 2         Accuracy:  0.97%
```

Everything after that point is a response to those three lines.

---

## The dataset, and the traps in it

**PhysioNet EEG Motor Movement/Imagery Database.** 109 subjects × 14 EDF
recordings, 64 channels, 160 Hz, ~1.4 GB.

| Runs | Condition | T0 | T1 | T2 |
|---|---|---|---|---|
| R01, R02 | baseline (eyes open / closed) | REST | — | — |
| R03, R07, R11 | **executed** | REST | LEFT FIST | RIGHT FIST |
| R04, R08, R12 | **imagined** | REST | LEFT FIST | RIGHT FIST |
| R05, R09, R13 | **executed** | REST | BOTH FISTS | BOTH FEET |
| R06, R10, R14 | **imagined** | REST | BOTH FISTS | BOTH FEET |

Four traps, all of which cost real time:

**1. `T1` does not mean one thing.** It is a left fist in R03 and both fists in
R05. Using the raw annotation code as the label — which is the natural thing to
do, and what the first version did — silently mixes two different movements into
one class. The mapping is run-type aware, lives in exactly one function per
pipeline, and is unit tested in all three
(`riemann/tests/test_label_mapping.py`, `bci/tests/test_mapping.py`,
`cnn/tests/test_label_mapping.py`).

**2. Channel names are non-standard.** They are `Fc5.`, `C3..`, `Cpz.` — trailing
dots, inconsistent capitalisation. MNE will not match those against a standard
montage, and it does not complain; you simply get no montage, no topomaps, and no
error. Names are stripped and uppercased, and then checked for collisions,
because `C3.` and `C3..` cleaning down to the same name would silently merge two
electrodes.

**3. Baseline runs and task runs produce different-shaped epochs.** Task epochs
come from annotations; baseline runs are continuous. The first version "handled"
this by dropping any run whose epochs were not 641 samples long, i.e. by throwing
away data because the windowing arithmetic was never nailed down. Here the window
is fixed at 0.5–4.0 s → `(4.0 - 0.5) × 160 + 1 = 561` samples, baseline runs are
sliced into 561-sample windows with a configurable stride, and 561 is asserted
everywhere (`test_epoch_shapes.py` in each pipeline).

**4. Executed movement flatters everything.** Odd task runs are physically
performed, even ones are imagined. Actual movement produces far cleaner
sensorimotor rhythms, so mixing the two inflates results for the case nobody
cares about. Every metric in this repository is reported three ways: `executed`,
`imagined`, `combined`.

---

## The key idea: decode in two stages

Rather than asking one classifier for five classes, ask two classifiers one
question each:

```
                          epoch
                            │
              ┌─────────────▼─────────────┐
              │  Stage A: REST vs ACTIVE  │   binary, sees everything
              └─────────────┬─────────────┘
                    ┌───────┴───────┐
                 REST             ACTIVE
                    │               │
               class 0   ┌──────────▼──────────┐
                         │      Stage B        │   4-class, trained ONLY on
                         │ LEFT│RIGHT│FISTS│FEET│   genuinely active epochs
                         └─────────────────────┘
```

Why this works:

- **Stage B never sees a REST epoch during training**, so it has no majority
  class to hide behind. The degenerate solution is not available to it.
- **Stage A is a roughly balanced binary problem**, which is a far more tractable
  thing to get right than a 5-way problem with a 55% prior.
- **It matches the actual control problem.** Stage A *is* the "should the chair
  move at all" gate — the safety-critical decision — and it can be tuned
  independently, with its own operating threshold, without disturbing the
  direction decoder.

The probabilities recombine cleanly:
`P(REST) = P_A(rest)`, `P(class k) = P_A(active) · P_B(k)`
(`riemann/riemann_eeg/hierarchical.py`, tested in `test_hierarchical_merge.py`).

All three pipelines implement it. It is the single highest-leverage decision in
the project — with it, every pipeline produces a usable confusion matrix; without
it, all of them collapse.

Later refinement: **family heads**. Rather than one 4-way Stage B, split it into
LEFT-vs-RIGHT and FISTS-vs-FEET heads with a router. Left-vs-right is a lateral
contrast; fists-vs-feet is a midline one. They are genuinely different
discriminations and forcing them through shared output units costs accuracy.
Worth ~0.03 balanced accuracy in both the classical and the CNN pipeline.

---

## Three pipelines

Same loader contract, same split, same metrics — so the differences are real.

### 1. Riemannian geometry — `riemann/`

Covariance matrices live on a manifold of symmetric positive definite matrices,
and the Riemannian metric on that manifold is invariant to invertible linear
transforms of the signal. That is a genuinely attractive property here: electrode
impedance and amplifier gain differ from subject to subject, and those are
exactly linear transforms.

```
epoch → 4 sub-bands (8-12, 12-16, 16-20, 20-30 Hz, order-4 Butterworth)
      → per-band covariance (OAS shrinkage)
      → SPD repair: symmetrise, floor eigenvalues with εI
      → tangent-space projection at the Riemannian mean
      → concatenate bands → class-weighted logistic regression
```

The SPD repair matters more than it sounds. Covariances estimated from 561
samples on 23 channels are not reliably positive definite, and the tangent-space
log map diverges the moment an eigenvalue touches zero. `ensure_spd_cov()`
symmetrises and floors the spectrum, and reports how many epochs needed it.

Per-band MDM with majority voting is implemented as an alternative fusion and is
selectable from the config; tangent-space concatenation won.

### 2. Classical filter-bank CSP — `bci/`

The standard against which everything else has to justify itself. If a deep
network cannot beat CSP+LDA, it is not earning its parameters.

```
epoch → 7 overlapping bands (8-12, 10-14, 12-16, 16-20, 20-24, 24-28, 26-30 Hz)
      → CSP per band (6 components, OAS-regularised)
      → log-variance features, concatenated
      → LDA with Ledoit-Wolf shrinkage (lsqr solver)
```

Shrinkage is not optional. With 7 bands × 6 components the covariance estimate
is nowhere near well-conditioned, and unregularised LDA produces confident
nonsense.

The refinement that helped most was routing Stage B by task type: if the trial is
already known to be an LR trial, LEFT-vs-RIGHT is a two-class problem instead of
a four-class one. Sample weights are also split by REST provenance — baseline-run
REST and task-run T0 REST are different distributions and get separate weights.

### 3. Deep learning — `cnn/`

Five architectures, ~75 config variants, a full ablation trail.

| Model | Idea |
|---|---|
| **EEGNet** | Depthwise-separable convolutions (Lawhern 2018). Temporal conv → depthwise spatial conv across all channels → separable conv. Few thousand parameters. |
| **ShallowFBCSPNet** | CSP expressed as a network: temporal conv → spatial conv → **square → average pool → log**. That nonlinearity *is* log-variance. |
| **FBCNet-Lite** | Bands filtered in parallel, per-band grouped spatial filters, variance pooling over time. |
| **EEGFusionNet** | Two branches — raw time and log-PSD — fused late, with learned per-branch scales and logit residuals. |
| **CNN-GRU / CNN-BiGRU** | Four Conv1D blocks → BiGRU → optional additive attention. Adapted from Sensors 2025 (PMID 40096214). **Best performer.** |
| **CNN-LSTM-Attention** | Band power over left/right ROI pairs → Conv1D → LSTM → additive attention. Operates on symmetry contrasts rather than raw time. |

Training runs up to six sequential phases per experiment — Stage A, Stage A
imagery fine-tune, Stage A family heads, Stage B LR, Stage B FF, Stage B imagery
fine-tune — each with independently configurable learning rate, batch size,
patience, augmentation profile, channel subset and time window.

Metrics are reimplemented in NumPy rather than imported from scikit-learn, to
keep this environment down to `torch` + `mne` + `numpy` and out of sklearn
version-compatibility trouble. `cnn/tests/test_metrics.py` checks them against
hand-computed values.

---

## Results

Nine held-out subjects, never seen in training. Chance is 0.20 for five classes,
0.50 for Stage A.

| Pipeline | Stage A bal. acc. | End-to-end 5-class bal. acc. | Macro-F1 |
|---|---|---|---|
| Riemann — tangent space + logreg | 0.585 | 0.245 | 0.196 |
| Classical — FBCSP + shrinkage LDA | 0.626 | 0.361 | 0.325 |
| CNN — EEGNet + EA + family heads + SMOTE | — | 0.650 | 0.609 |
| **CNN — CNN-GRU (Sensors 2025)** | — | **0.6785** | — |

Split by condition, best stable EEGNet configuration:

| Subset | Balanced accuracy | Macro-F1 | Accuracy |
|---|---|---|---|
| Combined | 0.650 | 0.609 | 0.668 |
| Executed | higher | — | — |
| Imagined | lower | — | — |

Per-class F1 for that run: `LEFT 0.579 · RIGHT 0.553 · FISTS 0.645 · FEET 0.504 ·
REST 0.766`.

FEET is consistently the weakest class, which is worth flagging: foot imagery is
midline and ought to be the most distinctive of the four. The 23-channel motor
montage may simply not have enough coverage around Cz to resolve it, which is
one of the more promising things left to try.

The gap between Riemann's Stage A (0.585, competitive) and its end-to-end score
(0.245, poor) localises the failure precisely: the geometry captures REST vs
ACTIVE fine, but 1104 concatenated tangent-space features from ~30k training
epochs is too many correlated dimensions for a linear model to separate four
active classes.

---

## What actually moved the needle

In order of effect, measured rather than assumed:

| Change | Effect |
|---|---|
| **Hierarchical two-stage decoding** | The difference between a working confusion matrix and 98% REST. Non-negotiable. |
| **Euclidean alignment** | 0.52 → 0.58. Whitening each subject's epochs by their own covariance removes exactly the per-subject scaling a subject-independent model cannot learn. Computed from *unlabelled* epochs, so it is legal on held-out subjects. |
| **SMOTE-style interpolation + balanced sampler** | 0.61 → 0.65. Interpolating between same-class epochs inside a stage, on top of the sampler. |
| **Family heads for Stage B** | 0.58 → 0.61. Lateral and midline contrasts are different problems. |
| **Subject-level splitting** | Lowered the numbers by 15–20% — and made them true. Window-level splits let a model memorise individuals. |
| **Balanced accuracy as the selection metric** | Selecting checkpoints on plain accuracy rewards exactly the collapse we were trying to avoid. |
| **3-subject smoke configs** | Cut the idea → verdict loop from hours to minutes. Every major variant has one. |
| **Spatial dropout in the CNN-GRU** | Dropping whole feature maps rather than individual samples. Neighbouring EEG timepoints are heavily correlated, so element-wise dropout is close to a no-op. |

---

## Methodology and leakage control

The results are only worth anything if the evaluation is honest, so:

- **Subject-level splits, asserted.** 100-subject training pool (90 inner train /
  10 inner validation), 9 subjects locked away as test. The split is generated
  from a seed, written to JSON in the run directory, and
  `assert_no_subject_overlap()` runs before any training.
- **Test subjects touch nothing.** Not training, not sampler fitting, not
  threshold calibration, not fine-tuning, not cache warm-up.
- **Normalisation is per-recording and label-free.** The REST z-score uses only
  T0 samples from that same recording. Euclidean alignment uses only that
  subject's own unlabelled epochs. Neither one can carry information across
  subjects.
- **Augmentation is train-only.** Gaussian noise, time shifts (±8 samples), and
  amplitude scaling never run at evaluation.
- **Cache keys are preprocessing-only.** Subject caches are keyed on a hash of the
  preprocessing signature, so a config change invalidates them rather than
  silently serving stale arrays.
- **Reproducibility.** Every run directory contains the resolved config, the
  subject split, package versions, per-epoch training history, and the metrics —
  enough to reconstruct exactly what produced a number.

Preserved run metadata from the real training runs is committed under each
pipeline's `outputs/` directory. Checkpoints and caches are not — they are
regenerable and large.

---

## Repository layout

```
wheelchair-bci/
├── prototype/            first attempt. kept deliberately: the way it failed
│                         is the reason everything else is shaped like it is
├── riemann/
│   ├── riemann_eeg/      constants, preprocess, epochs, features, models,
│   │                     hierarchical, dataset, cache, splits, metrics, plots
│   ├── configs/          full run + 3-subject smoke
│   ├── scripts/          train / evaluate / audit
│   ├── tests/            label mapping, SPD repair, windowing, split, merge
│   └── outputs/          preserved run metadata
├── bci/
│   ├── bci/              constants, data, features, hierarchical, split,
│   │                     metrics, visuals, config, utils
│   ├── configs/ scripts/ tests/ outputs/
├── cnn/
│   ├── src/eegmi/
│   │   ├── data/         loader, cache, dataset, splits, augment, smote,
│   │   │                 channel_selection, time_selection, audit
│   │   ├── models/       eegnet, shallow_fbcsp, fbcnet, fusion,
│   │   │                 paper_cnn_gru, paper_cla, heads
│   │   ├── train/        engine, losses, samplers, metrics, checkpointing
│   │   └── eval/         evaluate, plots, explain (gradient saliency)
│   ├── configs/          ~75 variants: full, 12/24-subject fast-iteration,
│   │                     3-subject smoke, ablations
│   ├── scripts/          train_cnn, train_composed, train_stagea_source,
│   │                     evaluate, evaluate_hybrid, audit_data
│   └── tests/ outputs/
├── data_loading_tests/   standalone loader verification, written before any
│                         pipeline existed, to make the data trustworthy first
└── docs/                 pitch, dataset notes, post-mortem, plan, lab notes
```

---

## Running it

The EEG data is not in this repository. Fetch it from PhysioNet:

```bash
mkdir -p data/eegmmidb && cd data/eegmmidb
aws s3 sync --no-sign-request s3://physionet-open/eegmmidb/1.0.0/ .
# or: wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" \
#         https://physionet.org/files/eegmmidb/1.0.0/
```

You should end up with `data/eegmmidb/S001` … `data/eegmmidb/S109`, 1526 `.edf`
files. Every config resolves the data root from `$EEGMMIDB_ROOT`, falling back to
`data/eegmmidb`.

```bash
python -m pip install -r requirements.txt
export EEGMMIDB_ROOT=$PWD/data/eegmmidb
```

**Check the data before trusting anything downstream:**

```bash
cd riemann && python -m scripts.audit_data --subjects S001 S002 S003
cd bci     && python -m scripts.audit_data --subjects S001 S002 S003
cd cnn     && python -m scripts.audit_data --subjects S001 S002 S003 --data-root $EEGMMIDB_ROOT
```

**Smoke test — 3 subjects, minutes not hours:**

```bash
cd riemann && python -m scripts.train_riemann   --config configs/riemann_smoke_3subjects.yaml
cd bci     && python -m scripts.train_classical --config configs/smoke_3subjects.yaml
cd cnn     && python -m scripts.train_cnn       --config configs/smoke_eegnet_3subjects.yaml
```

**Full runs:**

```bash
cd riemann && python -m scripts.train_riemann   --config configs/riemann.yaml
cd bci     && python -m scripts.train_classical --config configs/classical.yaml

cd cnn
# best result
python -m scripts.train_cnn --config configs/paper_bigru_stagea_smae_strict.yaml
# best stable EEGNet configuration
python -m scripts.train_cnn --config configs/eegnet_ea_family_stagea_strata_mixed_stagea_smote.yaml
# 12-subject fast iteration, for ablations
python -m scripts.train_cnn --config configs/fastiter_eegnet_ea_family_stagea_strata_mixed_12subjects.yaml
```

**Tests:**

```bash
for d in riemann bci cnn; do (cd $d && python -m pytest -q tests); done
```

Everything is CPU-only by design — the target hardware is a wheelchair
controller, not a workstation.

---

## What did not work

Recorded because negative results took just as long to produce:

- **Flat 5-class classification.** 98% REST, twice: once in the prototype, once
  again in the CNN pipeline six weeks later with far better plumbing. Weighted
  loss and a balanced sampler are not sufficient on their own.
- **ICA artefact removal.** `picard` was not importable in this environment so
  the branch was dead code for a fortnight; forcing `fastica` instead cost
  minutes per recording and changed nothing measurable. Motor rhythms are not an
  ocular-artefact problem.
- **Riemannian tangent-space concatenation end-to-end.** Competitive on Stage A,
  poor on Stage B. Too many correlated features for a linear model.
- **Per-band MDM with majority voting.** Slower and slightly worse than
  tangent-space concatenation. Left in as a config option.
- **ShallowFBCSPNet.** Below EEGNet in nearly every configuration, despite the
  cleaner theoretical motivation.
- **FBCNet-Lite.** Explicit filter-bank structure did not beat single-band models
  here.
- **Gamma band (30–40 Hz).** Actively hurt. Almost certainly EMG contamination
  from the executed-movement runs.
- **Per-trial z-scoring and EMA normalisation** in the prototype. Neither touched
  the collapse, because the collapse was a labelling and class-balance problem,
  not a scaling one.

---

## Open problems

- **The imagery gap.** Executed movement is decoded substantially better than
  imagined movement, and imagined is the one a real user has. Closing that gap
  matters more than another point of combined accuracy.
- **FEET is the weakest class** despite being midline and theoretically the most
  distinctive. Worth trying a montage with denser coverage around Cz.
- **Real-time inference.** Everything here is batch. Wheelchair control needs
  low-latency streaming decoding with a sliding window, and a rejection option
  for "not confident enough to move".
- **Domain adaptation.** No per-subject adaptation at deployment. Even 30 seconds
  of calibration would likely be worth several points, and AdaBN hooks are
  already in the evaluation path.
- **Ensembling the three pipelines.** Never tried. They fail differently enough
  that it should help.
- **Cross-dataset validation.** All results are EEGMMIDB only.

---

## References

- Lawhern et al. (2018), *EEGNet: A Compact Convolutional Network for EEG-based
  Brain-Computer Interfaces*
- Schirrmeister et al. (2017), *Deep learning with convolutional neural networks
  for EEG decoding and visualization* (ShallowFBCSPNet)
- Barachant et al. (2012), *Multiclass Brain-Computer Interface Classification by
  Riemannian Geometry*
- Ang et al. (2008), *Filter Bank Common Spatial Pattern (FBCSP)*
- He & Wu (2020), *Transfer Learning for BCIs: A Euclidean Space Data Alignment
  Approach*
- Sensors (2025), PMID 40096214 — CNN-GRU architecture adapted here
- Goldberger et al. (2000), *PhysioBank, PhysioToolkit, and PhysioNet*

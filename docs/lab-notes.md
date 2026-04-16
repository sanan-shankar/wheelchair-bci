# Lab notes

Running log. Newest at the bottom.

## 2026-02-17

First end-to-end training run of the notebook. 10 epochs, Adamax, lr 5e-5.

Loss starts around 1.10 and ends around 1.05. It is basically flat. Test
accuracy 49.8%.

Not obviously broken - three classes, 50% could mean something. Need the
per-class breakdown before I read anything into it.

## 2026-02-19

Added per-class accuracy. It is not learning anything:

```
Got 4517 / 9014 correct of val set (50.11)
Class 0 Accuracy: 98.24%
Class 1 Accuracy: 1.43%
Class 2 Accuracy: 0.97%
```

Class 0 is REST. It predicts REST for essentially every epoch and gets 50% for
free because half the dataset is REST. The "50% accuracy" is the class prior,
not a result.

Tried per-trial z-scoring and an EMA normaliser over time. Neither moved it.
Left both in as commented-out blocks.

## 2026-02-20

Ripped ICA out. `import picard` was failing so the branch never ran, and when I
forced fastica instead it added minutes per recording and changed nothing. Not
worth it for mu/beta rhythms.

Still 98% REST.

Starting to think the problem is not the model.

## 2026-02-22

Found it, or at least found *a* big one. `y = epochs.events[:, -1] - 1` uses the
raw annotation code, so T1 is class 1 everywhere. But T1 means "left fist" in
R03 and "both fists" in R05. Class 1 in my training set is two different
movements mixed together, and so is class 2.

So the labels have been wrong the entire time.

Writing up a proper post-mortem before touching any more code.

## 2026-03-04

Riemann pipeline, first full run. 100 train subjects, 9 held out.

```
end_to_end   combined        bal_acc=0.245  macro_f1=0.196
stage_a      combined        bal_acc=0.585  macro_f1=0.554
stage_a      executed_only   bal_acc=0.628
stage_a      imagery_only    bal_acc=0.433
```

Above chance (0.20) but not by much. Interesting bit is Stage A: 0.628 on
executed movement, 0.433 on imagery - i.e. worse than a coin flip on the
thing we actually care about. Executed movement is doing all the work.

The hierarchy is doing its job though. Nothing collapsed to REST.

## 2026-03-05

Tried per-band MDM with majority voting instead of tangent-space concatenation.
Slightly worse and much slower. Keeping ts_concat as the default and leaving MDM
selectable in the config.

Concatenating four bands of tangent-space vectors gives 23*24/2 = 276 features
per band, 1104 total, from ~30k training epochs. That is probably too many
correlated features for plain logistic regression to do anything clever with.

## 2026-03-13

Classical CSP+LDA run finished.

```
end_to_end   combined   bal_acc=0.361  macro_f1=0.325
end_to_end   executed   bal_acc=0.388
end_to_end   imagined   bal_acc=0.336
stage_a      combined   bal_acc=0.626
```

Comfortably better than Riemann end-to-end (0.361 vs 0.245) and the
executed/imagined gap is much smaller. Filter-bank CSP over seven overlapping
bands plus shrinkage LDA is a genuinely decent baseline.

Routing Stage B by task type helped more than anything else I tried here - if
you already know the trial is an LR trial, LEFT vs RIGHT is a two-class problem
rather than a four-class one.

## 2026-03-29

CNN, flat 5-class, EEGNet, weighted CE, balanced sampler.

Predicted counts on the validation subjects:

```
REST 18244  LEFT 402  RIGHT 233  FISTS 511  FEET 190
```

Same failure as the notebook, six weeks later, with better plumbing. Weighted
loss and a balanced sampler are not enough on their own.

Switching the CNN to the same Stage A / Stage B split the other two pipelines
use. Should have started there.

## 2026-04-01

Hierarchical CNN. Stage A 0.62 balanced on the inner validation subjects, Stage
B 0.44 over four classes. End to end 0.52.

Better than the classical pipeline, worse than I want. Stage B is the bottleneck
now, not REST.

## 2026-04-05

Euclidean alignment is the single biggest win so far. Whitening each subject's
epochs by their own covariance before the network sees them takes combined
balanced accuracy from 0.52 to 0.58.

Makes sense - it removes exactly the per-subject scaling that a
subject-independent model has no way to learn.

Important detail: it is computed per subject from unlabelled epochs, so it is
still legal to apply to held-out subjects.

## 2026-04-08

Split Stage B into two family heads (LEFT vs RIGHT, FISTS vs FEET) instead of
one four-way head, same trick that worked for the classical pipeline. 0.58 ->
0.61.

Also tried fine-tuning on imagery-only runs after the combined pass. Small but
consistent gain, keeping it behind a config flag.

## 2026-04-11

SMOTE-style interpolation between same-class epochs inside Stage A, on top of the
balanced sampler. 0.61 -> 0.65 combined.

```
Combined:  bal_acc=0.650  macro_f1=0.609  acc=0.668
per-class F1: LEFT 0.579  RIGHT 0.553  FISTS 0.645  FEET 0.504  REST 0.766
```

FEET is the weakest class, which is a bit surprising - foot imagery is midline
and should be the most distinctive. Possibly the 23-channel montage does not
have enough coverage around Cz.

## 2026-04-14

CNN-GRU from the Sensors 2025 paper (PMID 40096214), adapted to take the full
channel set rather than symmetric pairs. Four Conv1D blocks into a BiGRU with
spatial dropout.

**0.6785 balanced accuracy combined.** Best number of the project.

Spatial dropout is doing real work here - dropping whole feature maps rather
than individual samples is a much better fit for EEG, where neighbouring
timepoints are heavily correlated and element-wise dropout is nearly a no-op.

Summary of the whole thing:

| pipeline | stage A bal acc | end-to-end bal acc |
|---|---|---|
| riemann (tangent space + logreg) | 0.585 | 0.245 |
| classical (FBCSP + LDA) | 0.626 | 0.361 |
| CNN (EEGNet + EA + family heads + SMOTE) | - | 0.650 |
| CNN (CNN-GRU) | - | **0.6785** |

Chance is 0.20.

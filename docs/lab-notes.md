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

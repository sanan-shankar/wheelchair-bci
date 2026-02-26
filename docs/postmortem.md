# What went wrong with the first attempt

The notebook version trains, the loss goes down a bit, and the model is useless.
Val accuracy sits around 50% and the per-class breakdown says why:

```
Got 4517 / 9014 correct of val set (50.11)
Class 0 Accuracy: 98.24%
Class 1 Accuracy: 1.43%
Class 2 Accuracy: 0.97%
```

It has learned to say REST. Nothing else. 50% "accuracy" is just the REST prior.

Going through it honestly, there are five separate bugs and only one of them is
a modelling problem.

### 1. The labels are wrong

`y = epochs.events[:, -1] - 1` takes the raw annotation code. `T1` is a left fist
in R03 and both fists in R05, so class 1 in the training set is a mixture of two
different movements. Class 2 likewise. No model can fix that.

### 2. REST dominates and nothing accounts for it

Every task run is roughly half T0. Add the baseline runs and REST is ~50-60% of
all epochs. Plain cross-entropy on that is optimised by predicting the majority
class, and that is exactly what happened.

### 3. The split leaks

Epochs from all subjects go into one pool and get shuffled. Even with the
train/test subject ranges in the notebook, the *dataset* class is doing the
splitting per file, and there is no assertion anywhere that a subject cannot
appear on both sides. Any number produced this way is optimistic.

### 4. Epoch lengths are inconsistent

`if (X.shape[2] != 641): return None, None` - runs that produced a different
number of samples were silently dropped. That is not a fix, it is throwing away
data because the windowing maths was never pinned down.

### 5. ICA never actually ran

`import picard` fails in this environment, so the ICA branch was dead code the
whole time. It also cost minutes per recording when it did run, for no measurable
benefit on motor rhythms.

## Conclusion

The notebook is not worth patching. The label mapping, the split, and the class
balance all need to be structural rather than something you remember to do.

Rebuild properly:

- one loader with a hard contract - `X` float32 `[n, C, T]`, `y` int64, `meta`
  dataframe with subject / run / run_kind / task_type, and assertions on all of it
- run-type-aware label mapping in one place, with unit tests
- subject-level splits, saved to disk, with an explicit overlap assertion
- REST handled by design (decide REST vs ACTIVE first, then which movement)
- score executed and imagined separately, and report balanced accuracy

---

## Verified against the files

Ran the standalone loader over S001-S010 and counted labels per run type.
Confirms the table in the dataset notes: T1/T2 flip meaning between the
LR runs and the FF runs, and roughly half of every task run is T0.

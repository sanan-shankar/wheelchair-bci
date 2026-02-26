# Rebuild plan

## The one architectural decision

Do not ask a single classifier for five classes. It will answer REST.

Instead:

```
epoch
  |
  +-- Stage A: REST vs ACTIVE  (binary, sees everything)
        |
        +-- REST     -> class 0, done
        |
        +-- ACTIVE   -> Stage B: LEFT / RIGHT / FISTS / FEET (4-class,
                        trained only on genuinely active epochs)
```

Stage B never sees a REST epoch during training, so it cannot learn to hide
behind the majority class. Stage A is a balanced-ish binary problem, which is a
far easier thing to get right than a 5-way problem with a 55% prior.

For the wheelchair this is also the right shape: Stage A *is* the "should the
chair move at all" gate, and that is the safety-critical decision.

## Three pipelines, same contract

I want to know whether the hard part is the features or the model, so build three
independent decoders against the same loader, the same split, and the same
metrics:

1. **riemann** - covariances -> tangent space -> logistic regression.
   Strong prior, few parameters, should be robust across subjects.
2. **bci** - CSP / FBCSP + LDA. The classical motor-imagery baseline. If a deep
   model cannot beat this, the deep model is not earning its keep.
3. **cnn** - EEGNet and friends in PyTorch. Most capacity, most ways to fool
   myself, so it goes last once the evaluation harness is trustworthy.

Each one gets its own directory, its own config, its own tests, and writes a
timestamped run directory with the resolved config, the split, the metrics and
the package versions.

## Non-negotiables

- split by subject, assert no overlap, save the split
- balanced accuracy and macro-F1, never bare accuracy
- executed / imagined / combined reported separately every time
- seeds set and saved, configs snapshotted next to results
- unit test the label mapping in every pipeline

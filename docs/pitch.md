# Brain-controlled wheelchair - project pitch

## The problem

People with severe motor impairment (late-stage ALS, high cervical spinal cord
injury, locked-in syndrome) often keep intact motor *intention* while losing the
ability to act on it. Sip-and-puff controls and head switches need residual
movement. Eye trackers occupy the visual channel you would rather use for
looking where you are going.

A non-invasive BCI sidesteps all of that: the user imagines a movement, the
system decodes the intention from scalp EEG, the chair moves.

## What I want to build

A subject-independent decoder for four motor imagery commands plus an idle state:

| Imagined movement | Wheelchair command |
|---|---|
| left fist | turn left |
| right fist | turn right |
| both fists | forward |
| both feet | stop / reverse |
| nothing (rest) | do nothing |

The last row is the one everybody forgets and it is the most important one. A
chair that moves whenever the classifier feels like it is worse than useless.

## Why subject-independent

Almost every published EEGMMIDB number is within-subject: train on subject 12,
test on subject 12. That is a much easier problem and it does not describe the
product. A real user should be able to sit down and drive without spending an
hour recording calibration data first.

So: split by subject, never by trial. Hold out whole people.

## Success criteria

- Meaningfully above chance (0.20 for 5 classes) on subjects never seen in training
- Report *balanced* accuracy, because REST dominates the data
- Report imagined and executed movement separately - imagined is the hard one and
  the one that matters

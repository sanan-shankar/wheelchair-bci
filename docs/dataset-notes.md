# EEGMMIDB notes

Source: https://physionet.org/content/eegmmidb/1.0.0/

- 109 subjects, `S001` .. `S109`
- 14 EDF recordings each (`S001R01.edf` .. `S001R14.edf`), plus `.edf.event` files
- 64 channels, 160 Hz
- annotations are `T0`, `T1`, `T2`
- ~1.4 GB in total

## Run layout

This is the bit that is easy to get wrong.

| Runs | What happens | T0 | T1 | T2 |
|---|---|---|---|---|
| R01, R02 | baseline, eyes open / eyes closed | rest | - | - |
| R03, R07, R11 | **executed** left or right fist | rest | left fist | right fist |
| R04, R08, R12 | **imagined** left or right fist | rest | left fist | right fist |
| R05, R09, R13 | **executed** both fists or both feet | rest | both fists | both feet |
| R06, R10, R14 | **imagined** both fists or both feet | rest | both fists | both feet |

Two things follow from this table:

1. `T1` does **not** mean the same thing in every run. In R03 it is a left fist;
   in R05 it is both fists. Anything that treats the raw annotation code as the
   class label is training on scrambled labels.
2. Odd task runs are physically executed, even task runs are imagined. Imagined
   trials are the ones that matter for a real BCI and they are much weaker, so
   the two have to be scored separately or the executed trials will flatter the
   numbers.

## Channel names

They are not standard: `Fc5.`, `C3..`, `Cpz.` - trailing dots, inconsistent
capitalisation. MNE will not match those to `standard_1005`, so no montage, no
topomaps, and no obvious error either. Strip dots, uppercase, then check nothing
collapsed onto anything else.

## Sampling rate

S088, S089, S092 and S100 are recorded at 128 Hz, not 160 Hz. Check and
resample rather than assuming 160 Hz everywhere.

## Montage

![64 channel layout](64_channel_sharbrough.png)

Sharbrough 64-channel layout, from the PhysioNet page.

## Where the data lives

Nothing here hardcodes a path any more. Every config resolves the data root
from `$EEGMMIDB_ROOT`, falling back to `data/eegmmidb` relative to the repo.

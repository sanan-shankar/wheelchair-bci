# EEGMMIDB notes

Source: https://physionet.org/content/eegmmidb/1.0.0/

- 109 subjects, `S001` .. `S109`
- 14 EDF recordings each (`S001R01.edf` .. `S001R14.edf`), plus `.edf.event` files
- 64 channels, 160 Hz
- annotations are `T0`, `T1`, `T2`
- ~1.4 GB in total

Things that already tripped me up:

- The channel names are not standard. They are `Fc5.`, `C3..`, `Cpz.` - trailing
  dots, inconsistent capitalisation. MNE will not match those to `standard_1005`,
  so no montage, no topomaps, and no obvious error either. It just silently does
  nothing useful.
- A couple of subjects are recorded at a different sampling rate. Need to check
  and resample rather than assume 160 Hz everywhere.

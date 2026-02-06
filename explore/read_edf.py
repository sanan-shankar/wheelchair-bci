"""Poking at a single EEGMMIDB recording to see what is actually inside it."""

from pathlib import Path

import mne

DATA_ROOT = Path.home() / "Desktop" / "ML" / "files"
EDF = DATA_ROOT / "S001" / "S001R03.edf"

raw = mne.io.read_raw_edf(EDF, preload=False)

print(raw)
print("sampling rate:", raw.info["sfreq"])
print("n channels:", raw.info["nchan"])
print("duration (s):", raw.n_times / raw.info["sfreq"])
print("channels:", raw.info["ch_names"])

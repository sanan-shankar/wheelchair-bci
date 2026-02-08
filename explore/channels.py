"""EEGMMIDB channel names are non-standard: 'Fc5.', 'C3..', 'Cpz.'.

MNE will not match those against a standard montage, which means no topomaps and
no montage-based sanity checks. Strip the dots and uppercase everything.
"""

from pathlib import Path

import mne

DATA_ROOT = Path.home() / "Desktop" / "ML" / "files"
EDF = DATA_ROOT / "S001" / "S001R03.edf"


def clean(name: str) -> str:
    return name.replace(".", "").strip().upper()


raw = mne.io.read_raw_edf(EDF, preload=False, verbose="ERROR")

cleaned = [clean(ch) for ch in raw.ch_names]
for before, after in zip(raw.ch_names, cleaned):
    if before != after:
        print(f"{before!r:>8} -> {after!r}")

assert len(set(cleaned)) == len(cleaned), "cleaning collapsed two channels into one"

montage = mne.channels.make_standard_montage("standard_1005")
montage_upper = {ch.upper() for ch in montage.ch_names}
missing = [ch for ch in cleaned if ch not in montage_upper]
print("channels not in standard_1005 after cleaning:", missing)

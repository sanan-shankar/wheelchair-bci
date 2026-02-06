"""Poking at a single EEGMMIDB recording to see what is actually inside it."""

from pathlib import Path

import mne

DATA_ROOT = Path.home() / "Desktop" / "ML" / "files"


def describe(subject: str, run: int) -> None:
    edf = DATA_ROOT / subject / f"{subject}R{run:02d}.edf"
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")

    print("=" * 60)
    print(edf.name)
    print("sampling rate:", raw.info["sfreq"])
    print("n channels:", raw.info["nchan"])
    print("duration (s):", round(raw.n_times / raw.info["sfreq"], 2))

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    print("event_id:", event_id)
    print("n events:", len(events))

    # How long is each trial? Useful for picking tmin/tmax later.
    onsets = events[:, 0] / raw.info["sfreq"]
    if len(onsets) > 1:
        gaps = onsets[1:] - onsets[:-1]
        print("mean gap between events (s):", round(float(gaps.mean()), 3))


if __name__ == "__main__":
    describe("S001", 1)   # baseline, eyes open
    describe("S001", 3)   # executed left/right
    describe("S001", 4)   # imagined left/right
    describe("S001", 5)   # executed fists/feet

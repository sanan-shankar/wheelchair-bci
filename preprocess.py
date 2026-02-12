import pathlib
import re

import mne
import numpy as np

lrRun = {3, 4, 7, 8, 11, 12}
bothRun = {5, 6, 9, 10, 13, 14}


def extract_run_number(edf_path: str) -> int:
    name = pathlib.Path(edf_path).name
    m = re.search(r"R(\d+)\.edf$", name, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse run number from filename: {name}")
    return int(m.group(1))


def preprocess_one_edf(edf_path, l_freq=8.0, h_freq=40.0, tmin=0.0, tmax=4.0):
    edf_path = pathlib.Path(edf_path)
    run = extract_run_number(str(edf_path))

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="error")
    print("Original channels:", raw.ch_names)

    raw.pick_types(eeg=True)
    motor_chs = ["Fc3.", "Fc1.", "Fc2.", "Fc4.", "C3..", "C1..", "Cz..", "C2..", "C4..",
                 "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4."]
    raw.pick_channels(motor_chs, ordered=True)
    raw.filter(l_freq, h_freq)
    raw.set_eeg_reference("average", projection=False, verbose="error")

    events, event_id = mne.events_from_annotations(raw)

    if run in lrRun:
        semantic = {"T0": "rest", "T1": "left_fist", "T2": "right_fist"}
    elif run in bothRun:
        semantic = {"T0": "rest", "T1": "both_fists", "T2": "both_feet"}
    else:
        raise ValueError(f"{edf_path}: run R{run:02d} not in task runs (3-14).")

    sem_event_id = {semantic[k]: event_id[k] for k in ["T0", "T1", "T2"]}

    epochs = mne.Epochs(
        raw, events, event_id=sem_event_id,
        tmin=tmin, tmax=tmax,
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        verbose="error",
    )
    return epochs


if __name__ == "__main__":
    edf_path = r"C:\Users\Asus\OneDrive - Imperial College London\I-Explore\files\S001\S001R04.edf"
    epochs = preprocess_one_edf(edf_path)
    print(epochs)
    print("Epoch event_id:", epochs.event_id)

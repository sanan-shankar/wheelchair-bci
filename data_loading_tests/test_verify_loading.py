import numpy as np
import pandas as pd

from test_data_loading import (
    load_dataset,
    summarise_loaded_data,
    quick_event_sanity_check,
    plot_psd_check,
    EpochingConfig,
    ChannelConfig,
)

FILES_DIR = "/Users/sanan/Desktop/ML/my-ml1/files"

# 1) Sanity check: do we see T0/T1/T2 in a known file?
quick_event_sanity_check(FILES_DIR, subject="S001", run=4)   # imagined L/R
quick_event_sanity_check(FILES_DIR, subject="S001", run=3)   # executed L/R
quick_event_sanity_check(FILES_DIR, subject="S001", run=6)   # imagined fists/feet

# 2) Optional PSD check (pick motor channels)
motor_picks = ["C3", "C4", "CZ", "CP3", "CP4", "FC3", "FC4"]
plot_psd_check(FILES_DIR, subject="S001", run=4, picks=motor_picks)

# 3) Load a small subset first (fast)
ep_cfg = EpochingConfig(
    bandpass=(8, 30),
    notch=None,
    tmin=0.5,
    tmax=4.0,
    baseline_window_sec=2.0,
    baseline_step_sec=2.0
)
ch_cfg = ChannelConfig(pick_motor_subset=True)

X, y, meta = load_dataset(FILES_DIR, ep_cfg=ep_cfg, ch_cfg=ch_cfg, subjects=["S001", "S002", "S003"])

summarise_loaded_data(X, y, meta)

# 4) Basic numeric sanity checks (no NaNs, plausible scale)
print("\nData checks:")
print("  any NaNs in X?", np.isnan(X).any())
print("  X mean (approx):", float(X.mean()))
print("  X std (approx):", float(X.std()))
print("  min/max:", float(X.min()), float(X.max()))

# 5) Verify you have both executed + imagined active samples
active = meta[meta["label"] != 0]
print("\nExecuted vs Imagined ACTIVE sample counts:")
print(active["run_kind"].value_counts())

# 6) Verify class distribution in ACTIVE (4-class)
active_y = active["label"].to_numpy()
print("\nActive label counts:")
print(pd.Series(active_y).value_counts().sort_index())
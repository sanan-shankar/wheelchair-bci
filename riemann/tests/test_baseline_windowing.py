import numpy as np

from riemann_eeg.epochs import window_baseline_data


def test_baseline_windowing_matches_epoch_length():
    x = np.random.randn(23, 1300).astype(np.float32)
    windows, dropped = window_baseline_data(x, window_size=561, stride=561)
    assert windows.shape == (2, 23, 561)
    assert dropped == 178

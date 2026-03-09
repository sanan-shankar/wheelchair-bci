import numpy as np

from riemann_eeg.features import bandpass_epochs


def test_bandpass_preserves_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 23, 561)).astype(np.float32)
    Y = bandpass_epochs(X, sfreq=160.0, band=(8.0, 12.0), order=4)
    assert Y.shape == X.shape
    assert Y.dtype == np.float32

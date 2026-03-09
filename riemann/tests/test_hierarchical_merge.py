import numpy as np

from riemann_eeg.hierarchical import combine_stage_probabilities


def test_hierarchical_probability_merge():
    pa = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=float)  # [rest, active]
    pb = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=float,
    )
    out = combine_stage_probabilities(pa, np.array([0, 1]), pb, np.array([1, 2, 3, 4]))
    assert out.shape == (2, 5)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.isclose(out[0, 0], 0.7)
    assert np.allclose(out[1, 1:], 0.8 * 0.25)

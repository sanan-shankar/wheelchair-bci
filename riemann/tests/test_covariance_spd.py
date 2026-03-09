import numpy as np

from riemann_eeg.features import ensure_spd_cov, ensure_spd_covs


def test_spd_fix_single_covariance():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)  # one negative eigenvalue
    fixed, changed = ensure_spd_cov(cov, eps=1e-6, tol=1e-10)
    assert changed is True
    assert np.all(np.linalg.eigvalsh(fixed) > 0)


def test_spd_fix_batch_covariances():
    covs = np.stack([np.eye(3), np.array([[1.0, 0.9, 0.9], [0.9, 0.1, 0.9], [0.9, 0.9, 0.1]])], axis=0)
    fixed, n_fixed = ensure_spd_covs(covs)
    assert fixed.shape == covs.shape
    assert n_fixed >= 1

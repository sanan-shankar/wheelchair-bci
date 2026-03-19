from bci.data import compute_epoch_n_times, compute_epoch_sample_offsets


def test_epoch_n_times_is_561():
    assert compute_epoch_n_times(160.0, 0.5, 4.0) == 561


def test_epoch_offsets_match_561():
    start, stop, n_times = compute_epoch_sample_offsets(160.0, 0.5, 4.0)
    assert start == 80
    assert stop == 640
    assert n_times == 561
    assert stop - start + 1 == 561


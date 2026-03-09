from riemann_eeg.splits import assert_no_subject_overlap, make_subject_split


def test_subject_split_sizes_and_no_overlap():
    subjects = [f"S{i:03d}" for i in range(1, 110)]
    split = make_subject_split(subjects, n_test=9, seed=123)
    assert len(split["train_subjects"]) == 100
    assert len(split["test_subjects"]) == 9
    assert_no_subject_overlap(split["train_subjects"], split["test_subjects"])

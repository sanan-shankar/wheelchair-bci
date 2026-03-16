from bci.split import make_subject_split


def test_split_is_deterministic_and_disjoint():
    subjects = [f"S{i:03d}" for i in range(1, 110)]
    s1 = make_subject_split(subjects, n_train=100, n_test=9, seed=42)
    s2 = make_subject_split(subjects, n_train=100, n_test=9, seed=42)
    assert s1 == s2
    assert len(set(s1["train_subjects"]) & set(s1["test_subjects"])) == 0
    assert len(s1["train_subjects"]) == 100
    assert len(s1["test_subjects"]) == 9


from riemann_eeg.constants import LABEL_FEET, LABEL_FISTS, LABEL_LEFT, LABEL_RIGHT, event_desc_to_label


def test_lr_runs_mapping():
    assert event_desc_to_label("R03", "T1")[0] == LABEL_LEFT
    assert event_desc_to_label("R03", "T2")[0] == LABEL_RIGHT
    assert event_desc_to_label("R12", "T1")[0] == LABEL_LEFT
    assert event_desc_to_label("R12", "T2")[0] == LABEL_RIGHT


def test_ff_runs_mapping():
    assert event_desc_to_label("R05", "T1")[0] == LABEL_FISTS
    assert event_desc_to_label("R05", "T2")[0] == LABEL_FEET
    assert event_desc_to_label("R14", "T1")[0] == LABEL_FISTS
    assert event_desc_to_label("R14", "T2")[0] == LABEL_FEET

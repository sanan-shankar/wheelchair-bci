from bci.constants import (
    LABEL_BOTH_FEET,
    LABEL_BOTH_FISTS,
    LABEL_LEFT_FIST,
    LABEL_REST,
    LABEL_RIGHT_FIST,
    map_task_event_to_label,
)


def test_lr_mapping():
    assert map_task_event_to_label("R03", "T0") == LABEL_REST
    assert map_task_event_to_label("R03", "T1") == LABEL_LEFT_FIST
    assert map_task_event_to_label("R03", "T2") == LABEL_RIGHT_FIST


def test_ff_mapping():
    assert map_task_event_to_label("R05", "T0") == LABEL_REST
    assert map_task_event_to_label("R05", "T1") == LABEL_BOTH_FISTS
    assert map_task_event_to_label("R05", "T2") == LABEL_BOTH_FEET


def test_imagined_runs_follow_same_semantics():
    assert map_task_event_to_label("R04", "T1") == LABEL_LEFT_FIST
    assert map_task_event_to_label("R06", "T2") == LABEL_BOTH_FEET


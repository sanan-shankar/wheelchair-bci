import numpy as np

from bci.hierarchical import stitch_hierarchical_predictions


def test_hierarchical_stitching_respects_rest_gate():
    stage_a = np.array([0, 1, 1, 0, 1], dtype=int)  # 0=REST, 1=ACTIVE
    stage_b = np.array([4, 2, 3, 1, 4], dtype=int)  # labels 1..4, ignored when stage_a==0
    y_pred = stitch_hierarchical_predictions(stage_a, stage_b)
    assert y_pred.tolist() == [0, 2, 3, 0, 4]


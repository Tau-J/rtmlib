"""Tests for `pose_estimation/post_processings.py`, in particular the
`_combine_axis_scores` helper used by `get_simcc_maximum` (2D) and
`get_simcc_maximum3d`.

These verify that both `get_simcc_maximum` and `get_simcc_maximum3d`
combine per-axis max responses via the element-wise minimum, matching
MMPose.
"""
import numpy as np
import pytest

from rtmlib.tools.pose_estimation.post_processings import (
    _combine_axis_scores, get_simcc_maximum, get_simcc_maximum3d)


def test_combine_axis_scores_mean():
    x = np.array([0.2, 0.8])
    y = np.array([0.6, 0.4])
    result = _combine_axis_scores(x, y, method='mean')
    assert np.allclose(result, [0.4, 0.6])


def test_combine_axis_scores_min():
    x = np.array([0.2, 0.8])
    y = np.array([0.6, 0.4])
    result = _combine_axis_scores(x, y, method='min')
    assert np.allclose(result, [0.2, 0.4])


def test_combine_axis_scores_invalid_method():
    with pytest.raises(ValueError):
        _combine_axis_scores(np.array([0.1]), np.array([0.2]), method='max')


def test_get_simcc_maximum_uses_min():
    rng = np.random.RandomState(11)
    simcc_x = rng.rand(2, 17, 384).astype(np.float32)
    simcc_y = rng.rand(2, 17, 512).astype(np.float32)

    locs, vals = get_simcc_maximum(simcc_x.copy(), simcc_y.copy())

    max_val_x = simcc_x.reshape(-1, 384).max(axis=1)
    max_val_y = simcc_y.reshape(-1, 512).max(axis=1)
    expected_vals = np.minimum(max_val_x, max_val_y).reshape(2, 17)

    assert locs.shape == (2, 17, 2)
    assert vals.shape == (2, 17)
    assert np.allclose(vals, expected_vals)


def test_get_simcc_maximum_suppresses_weak_axis():
    simcc_x = np.array([[[0.1, 0.9, 0.2]]], dtype=np.float32)
    simcc_y = np.array([[[0.0, 0.05, -0.1]]], dtype=np.float32)

    locs, vals = get_simcc_maximum(simcc_x, simcc_y)

    assert np.allclose(vals, [[0.05]])
    assert np.allclose(locs, [[[1.0, 1.0]]])

    simcc_y_zero = np.array([[[-0.2, 0.0, -0.1]]], dtype=np.float32)
    locs_zero, vals_zero = get_simcc_maximum(simcc_x, simcc_y_zero)

    assert np.allclose(vals_zero, [[0.0]])
    assert np.allclose(locs_zero, [[[-1.0, -1.0]]])


def test_get_simcc_maximum3d_uses_min():
    rng = np.random.RandomState(11)
    simcc_x = rng.rand(2, 17, 128).astype(np.float32)
    simcc_y = rng.rand(2, 17, 128).astype(np.float32)
    simcc_z = rng.rand(2, 17, 128).astype(np.float32)

    locs, vals = get_simcc_maximum3d(simcc_x.copy(), simcc_y.copy(),
                                     simcc_z.copy())

    max_val_x = simcc_x.reshape(-1, 128).max(axis=1)
    max_val_y = simcc_y.reshape(-1, 128).max(axis=1)
    expected_vals = np.minimum(max_val_x, max_val_y).reshape(2, 17)

    assert locs.shape == (2, 17, 3)
    assert vals.shape == (2, 17)
    assert np.allclose(vals, expected_vals)


def test_get_simcc_maximum_and_3d_agree():
    rng = np.random.RandomState(7)
    simcc_x = rng.rand(2, 17, 64).astype(np.float32)
    simcc_y = rng.rand(2, 17, 64).astype(np.float32)
    simcc_z = rng.rand(2, 17, 64).astype(np.float32)

    _, vals_2d = get_simcc_maximum(simcc_x.copy(), simcc_y.copy())
    _, vals_3d = get_simcc_maximum3d(simcc_x.copy(), simcc_y.copy(),
                                     simcc_z.copy())
    assert np.allclose(vals_2d, vals_3d)

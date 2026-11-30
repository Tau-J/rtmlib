"""Tests for the opt-in `return_scores` flag on the low-level detectors.

Contract:
  * `return_scores` is keyword-only and defaults to False, so every
    existing call site (including all high-level solutions) gets exactly
    the same return value as before;
  * when True, a 1-D array of per-box scores, aligned with the returned
    boxes, is appended as the LAST returned element:
        det_mode='human'      -> (boxes, scores)
        det_mode='multiclass' -> (boxes, cls_inds, scores)
  * the scores go through exactly the same filtering (score threshold,
    NMS, human-class filter) as the boxes.
"""
import inspect

import numpy as np
import pytest

from rtmlib.tools.object_detection.rfdetr import RFDETR
from rtmlib.tools.object_detection.rtmdet import RTMDet
from rtmlib.tools.object_detection.yolox import YOLOX

DETECTOR_CLASSES = [YOLOX, RTMDet, RFDETR]
INPUT_SIZE = (64, 64)


def _nms_free_outputs(num_classes=3):
    """Raw (cx, cy, w, h, obj, cls...) head output with two well-separated
    anchors: anchor 10 -> class 0 (score 0.9), anchor 20 -> class 2
    (score 0.8). Everything else has zero objectness."""
    strides = [8, 16, 32]
    total = sum((INPUT_SIZE[0] // s) * (INPUT_SIZE[1] // s) for s in strides)
    raw = np.zeros((1, total, 5 + num_classes), dtype=np.float32)
    raw[0, 10, 2:4] = 0.01
    raw[0, 10, 4], raw[0, 10, 5] = 1.0, 0.9
    raw[0, 20, 2:4] = 0.01
    raw[0, 20, 4], raw[0, 20, 7] = 1.0, 0.8
    return raw


def _baked_in_nms_outputs():
    boxes = np.array([[[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 3, 3]]],
                     dtype=np.float32)
    scores = np.array([[0.95, 0.5, 0.1]], dtype=np.float32)
    return np.concatenate([boxes, scores[..., None]], axis=-1)


def _rfdetr_outputs():
    # 3 queries, 1 background + 3 foreground classes.
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2],
                       [0.2, 0.2, 0.1, 0.1],
                       [0.8, 0.8, 0.1, 0.1]]], dtype=np.float32)
    logits = np.full((1, 3, 4), -10.0, dtype=np.float32)
    logits[0, 0, 1] = 2.0   # person, sigmoid ~0.88
    logits[0, 1, 3] = 1.0   # class 2, sigmoid ~0.73
    logits[0, 2, 1] = -3.0  # person, below threshold
    return boxes, logits


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------
# Signature contract
# --------------------------------------------------------------------------
@pytest.mark.parametrize('cls', DETECTOR_CLASSES)
def test_return_scores_is_keyword_only_and_off_by_default(cls):
    param = inspect.signature(cls.__init__).parameters['return_scores']
    assert param.kind == inspect.Parameter.KEYWORD_ONLY
    assert param.default is False
    assert cls(onnx_model='fake.onnx').return_scores is False


# --------------------------------------------------------------------------
# YOLOX
# --------------------------------------------------------------------------
class TestYOLOXScores:

    def _det(self, **kw):
        return YOLOX(onnx_model='fake.onnx', model_input_size=INPUT_SIZE,
                     **kw)

    def test_default_return_unchanged(self):
        out = self._det().postprocess(_nms_free_outputs(), ratio=1.0)
        assert isinstance(out, np.ndarray) and out.shape[1] == 4

    def test_nms_free_human(self):
        det = self._det(return_scores=True, score_thr=0.5)
        boxes, scores = det.postprocess(_nms_free_outputs(), ratio=1.0)
        ref = self._det(score_thr=0.5).postprocess(_nms_free_outputs(),
                                                    ratio=1.0)
        assert np.allclose(boxes, ref)
        assert scores.shape == (boxes.shape[0], )
        # Deliberately class-agnostic: YOLOX's NMS-free 'human' branch does
        # not currently filter to class 0 (unlike RTMDet); that is a
        # separate issue and must not be locked in by this test.
        assert np.all(scores > 0.5)

    def test_nms_free_multiclass_alignment(self):
        det = self._det(det_mode='multiclass', return_scores=True,
                        score_thr=0.5)
        boxes, cls_inds, scores = det.postprocess(_nms_free_outputs(),
                                                  ratio=1.0)
        by_cls = dict(zip(cls_inds.tolist(), np.round(scores, 3).tolist()))
        assert by_cls == {0: 0.9, 2: 0.8}

    def test_nms_free_empty(self):
        raw = np.zeros_like(_nms_free_outputs())
        boxes, scores = self._det(return_scores=True).postprocess(raw, 1.0)
        assert len(boxes) == 0 and len(scores) == 0

    def test_baked_in_nms_human(self):
        det = self._det(return_scores=True)
        boxes, scores = det.postprocess(_baked_in_nms_outputs(), ratio=2.0)
        # Baked-in NMS branch keeps its hard-coded 0.3 cutoff.
        assert np.allclose(scores, [0.95, 0.5])
        assert np.allclose(boxes, _baked_in_nms_outputs()[0, :2, :4] / 2.0)


# --------------------------------------------------------------------------
# RTMDet
# --------------------------------------------------------------------------
class TestRTMDetScores:

    def _det(self, **kw):
        return RTMDet(onnx_model='fake.onnx', model_input_size=INPUT_SIZE,
                      **kw)

    def test_default_return_unchanged(self):
        out = self._det().postprocess(_nms_free_outputs(), ratio=1.0)
        assert isinstance(out, np.ndarray) and out.shape == (1, 4)

    def test_nms_free_human_filter_applies_to_scores(self):
        det = self._det(return_scores=True)
        boxes, scores = det.postprocess(_nms_free_outputs(), ratio=1.0)
        assert boxes.shape == (1, 4)
        assert np.allclose(scores, [0.9])

    def test_nms_free_multiclass_alignment(self):
        det = self._det(det_mode='multiclass', return_scores=True)
        boxes, cls_inds, scores = det.postprocess(_nms_free_outputs(),
                                                  ratio=1.0)
        by_cls = dict(zip(cls_inds.tolist(), np.round(scores, 3).tolist()))
        assert by_cls == {0: 0.9, 2: 0.8}

    def test_nms_free_empty(self):
        raw = np.zeros_like(_nms_free_outputs())
        boxes, scores = self._det(return_scores=True).postprocess(raw, 1.0)
        assert boxes.shape == (0, 4) and scores.shape == (0, )

    def test_baked_in_nms_human(self):
        det = self._det(return_scores=True, score_thr=0.4)
        boxes, scores = det.postprocess(_baked_in_nms_outputs(), ratio=1.0)
        assert np.allclose(scores, [0.95, 0.5])
        assert boxes.shape == (2, 4)


# --------------------------------------------------------------------------
# RFDETR
# --------------------------------------------------------------------------
class TestRFDETRScores:

    def _det(self, **kw):
        return RFDETR(onnx_model='fake.onnx', **kw)

    def test_default_return_unchanged(self):
        out = self._det().postprocess(list(_rfdetr_outputs()),
                                      np.array([100., 200.]))
        assert isinstance(out, np.ndarray) and out.shape == (1, 4)

    def test_human(self):
        det = self._det(return_scores=True)
        boxes, scores = det.postprocess(list(_rfdetr_outputs()),
                                        np.array([100., 200.]))
        assert boxes.shape == (1, 4)
        assert np.allclose(scores, [_sigmoid(2.0)])

    def test_multiclass_alignment(self):
        det = self._det(det_mode='multiclass', return_scores=True)
        boxes, cls_inds, scores = det.postprocess(list(_rfdetr_outputs()),
                                                  np.array([100., 200.]))
        by_cls = dict(zip(cls_inds.tolist(), scores.tolist()))
        assert np.isclose(by_cls[0], _sigmoid(2.0))
        assert np.isclose(by_cls[2], _sigmoid(1.0))

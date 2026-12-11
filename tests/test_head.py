import os

import numpy as np
import pytest

from ovos_ww_plugin_loom.head import GRUHead

MODEL = os.environ.get("WW_HEAD_ONNX", os.path.join(os.path.dirname(__file__), "data", "wakehubert_hey_mycroft_streaming.onnx"))


@pytest.mark.skipif(not os.path.exists(MODEL), reason="head model not downloaded")
def test_numpy_head_matches_onnxruntime():
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(MODEL)
    rng = np.random.default_rng(0)
    head = GRUHead(MODEL)
    for _ in range(5):
        feats = rng.normal(0, 2, (head.window, 128)).astype(np.float32)
        expected = float(sess.run(None, {"features": feats[None]})[0].reshape(-1)[0])
        head.clear()
        head.push(feats)
        assert head.logit() == pytest.approx(expected, abs=1e-4)


@pytest.mark.skipif(not os.path.exists(MODEL), reason="head model not downloaded")
def test_metadata():
    head = GRUHead(MODEL)
    assert head.window == 75
    assert head.threshold == 0.49
    assert head.streamed

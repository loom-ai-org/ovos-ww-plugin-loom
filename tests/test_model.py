"""Real model on silence. Runs only with loom-py-rt and LOOM_PRECISE_GGUF set."""
import os

import pytest

pytest.importorskip("loom")
path = os.environ.get("LOOM_PRECISE_GGUF")
pytestmark = pytest.mark.skipif(not path or not os.path.isfile(path), reason="LOOM_PRECISE_GGUF not set")

import ovos_ww_plugin_loom as plugin


def test_silence_scores_low():
    ww = plugin.LoomWakeWord("hey mycroft", {"model": path})
    window = [0.0] * 24000
    p = ww.model.speech2class.infer(window).probability("wake")[0]
    assert p < 0.5
    for _ in range(20):
        ww.update(b"\0\0" * 3200)
        assert not ww.found_wake_word()

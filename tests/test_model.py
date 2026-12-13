"""Real models. Runs only with loom-py-rt and LOOM_PRECISE_GGUF (the full-window graph) set."""
import os
import struct
import wave
from pathlib import Path

import pytest

loom = pytest.importorskip("loom")
path = os.environ.get("LOOM_PRECISE_GGUF")
pytestmark = pytest.mark.skipif(not path or not os.path.isfile(path), reason="LOOM_PRECISE_GGUF not set")

import ovos_ww_plugin_loom as plugin


def test_silence_does_not_trigger():
    ww = plugin.LoomWakeWord("hey mycroft", {})
    for _ in range(20):
        ww.update(b"\0\0" * 3200)
        assert not ww.found_wake_word()


def test_split_graphs_match_the_full_window_graph():
    full = loom.Model.from_file(path, "cpu")
    ww = plugin.LoomWakeWord("hey mycroft", {"hop_ms": 50})
    raw = []
    ww.family.score = lambda clf, feats: raw.append(
        clf.speech2class.infer(feats).probability("wake")[0]) or 0.0
    with wave.open(str(Path(__file__).parent / "data" / "hey_mycroft_espeak.wav")) as w:
        clip = w.readframes(w.getnframes())
    samples = [0] * 8000 + list(struct.unpack(f"<{len(clip) // 2}h", clip))
    samples += [0] * (-len(samples) % 800 + 16000)
    ww.update(struct.pack(f"<{len(samples)}h", *samples))
    assert len(raw) == len(samples) // 800
    assert max(raw) > 0.9  # the clip holds the wake word
    for i, p in enumerate(raw):
        end = 800 * (i + 1)
        window = [s / 32768.0 for s in samples[max(0, end - 24000):end]]
        window = [0.0] * (24000 - len(window)) + window
        expected = full.speech2class.infer(window).probability("wake")[0]
        assert abs(p - expected) < 1e-4, (i, p, expected)

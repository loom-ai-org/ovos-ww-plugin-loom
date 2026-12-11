"""Stream real audio through the plugin in 80 ms chunks.

tests/data holds three synthetic "hey mycroft" clips from
TigreGotico/synthetic-wakeword-hey_mycroft (train/original) and jfk.wav (speech without the wake word).
"""
import glob
import os
import wave

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), "data")
POSITIVES = sorted(glob.glob(os.path.join(DATA, "hey_mycroft_*.wav")))
pytestmark = pytest.mark.skipif(not POSITIVES, reason="test audio not downloaded")


def load(path):
    with wave.open(path) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
        rate = w.getframerate()
    if rate != 16000:
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.arange(n) * rate / 16000, np.arange(len(audio)), audio)
    return audio.astype("<i2")


def detections(engine, audio):
    padded = np.concatenate([np.zeros(32000, "<i2"), audio, np.zeros(16000, "<i2")])
    hits = 0
    for start in range(0, len(padded), 1280):
        engine.update(padded[start:start + 1280].tobytes())
        hits += engine.found_wake_word()
    return hits


@pytest.fixture(scope="module")
def engine():
    from ovos_ww_plugin_loom import LoomWakeWordPlugin
    return LoomWakeWordPlugin("hey mycroft", {"model": os.path.join(DATA, "wakehubert_hey_mycroft_streaming.onnx")})


@pytest.mark.parametrize("path", POSITIVES, ids=os.path.basename)
def test_wake_word_detected(engine, path):
    engine.reset()
    assert detections(engine, load(path)) == 1


def test_other_speech_not_detected(engine):
    engine.reset()
    assert detections(engine, load(os.path.join(DATA, "jfk.wav"))) == 0

import random
import struct
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

import ovos_ww_plugin_loom as plugin


SILENCE = [-1.0] * 13  # the fake frame model returns this for the silence frame


class FakeSpeech2Class:
    def __init__(self, scores):
        self.scores = list(scores)
        self.features = []

    def infer(self, features):
        self.features.append(list(features))
        p = self.scores.pop(0) if len(self.features) > 1 else 0.0  # first call is the warm-up
        return SimpleNamespace(probability=lambda label: [p])


class FakeClassifier:
    def __init__(self, scores):
        self.speech2class = FakeSpeech2Class(scores)


class FakeFrameModel:
    """The silence call returns -1s. Call k after it returns k repeated 13 times."""

    def __init__(self):
        self.frames = []

    def embed(self, frame):
        self.frames.append(list(frame))
        return list(SILENCE) if len(self.frames) == 1 else [float(len(self.frames) - 1)] * 13


def install(monkeypatch, scores=()):
    frame, clf = FakeFrameModel(), FakeClassifier(scores)
    calls = []

    def from_file(path, device):
        calls.append((path, device))
        return frame if "frame" in Path(path).name else clf

    monkeypatch.setattr(plugin, "loom", SimpleNamespace(Model=SimpleNamespace(from_file=from_file)))
    return frame, clf, calls


def make(monkeypatch, scores=(), **config):
    frame, clf, calls = install(monkeypatch, scores)
    config = {"frame_model": "frame.gguf", "classifier_model": "clf.gguf", **config}
    return plugin.LoomWakeWord("hey mycroft", config), frame, clf, calls


def pcm(values):
    return struct.pack(f"<{len(values)}h", *values)


# Reference copy of the Mycroft Precise TriggerDetector (ovos-ww-plugin-precise-onnx).
class OriginalTrigger:
    def __init__(self, chunk_size, sensitivity=0.5, trigger_level=3):
        self.chunk_size = chunk_size
        self.sensitivity = sensitivity
        self.trigger_level = trigger_level
        self.activation = 0

    def update(self, prob):
        chunk_activated = prob > 1.0 - self.sensitivity
        if chunk_activated or self.activation < 0:
            self.activation += 1
            has_activated = self.activation > self.trigger_level
            if has_activated or chunk_activated and self.activation < 0:
                self.activation = -(8 * 2048) // self.chunk_size
            if has_activated:
                return True
        elif self.activation > 0:
            self.activation -= 1
        return False


def test_trigger_matches_original():
    rng = random.Random(7)
    for sensitivity, level in ((0.5, 3), (0.3, 1), (0.8, 5)):
        scores = [rng.random() ** 0.5 for _ in range(500)]
        ours = plugin.TriggerDetector(sensitivity, level, lockout=8)
        ref = OriginalTrigger(2048, sensitivity, level)
        got = [ours.update(p) for p in scores]
        assert got == [ref.update(p) for p in scores]
        assert any(got)


def test_decoder_values():
    # Values from the original numpy ThresholdDecoder with mu_stds=((6, 4),), center=0.2.
    d = plugin.ThresholdDecoder(((6, 4),), 0.2)
    assert (d.min_out, d.max_out, len(d.cd)) == (-10, 22, 6400)
    assert d.decode(0.0) == 0.0 and d.decode(1.0) == 1.0
    assert d.decode(0.5) == pytest.approx(0.5 * 0.0668072 / 0.2, abs=2e-3)  # logit 0 -> z = -1.5
    assert d.decode(0.9) < d.decode(0.99) < d.decode(0.99999)
    assert d.decode(0.99999) > 0.9


def test_decoder_matches_normal_cdf():
    from math import erf, sqrt
    d = plugin.ThresholdDecoder(((6, 4),), 0.2)
    for raw in (0.001, 0.1, 0.5, 0.9, 0.999):
        z = (plugin.ThresholdDecoder.asigmoid(raw) - 6) / 4
        cdf = 0.5 * (1 + erf(z / sqrt(2)))  # independent normal cdf
        cp = cdf
        expected = 0.5 * cp / 0.2 if cp < 0.2 else 0.5 + 0.5 * (cp - 0.2) / 0.8
        assert d.decode(raw) == pytest.approx(expected, abs=5e-3)


def test_hop_scheduling(monkeypatch):
    ww, frame, clf, calls = make(monkeypatch, [0.1] * 10, hop_ms=200)
    assert calls == [("frame.gguf", "cpu"), ("clf.gguf", "cpu")]
    assert ww.hop_frames == 4
    assert frame.frames == [[0.0] * 1600]  # silence frame
    assert clf.speech2class.features == [SILENCE * 29]  # warm-up
    chunk = pcm([100] * 800)  # one frame per 800 samples
    for _ in range(3):
        ww.update(chunk)
    assert len(clf.speech2class.features) == 1
    ww.update(chunk)
    assert len(clf.speech2class.features) == 2
    for _ in range(4):
        ww.update(chunk)
    assert len(clf.speech2class.features) == 3


def test_each_frame_is_1600_samples_with_800_overlap(monkeypatch):
    ww, frame, _, _ = make(monkeypatch, [0.1] * 5, hop_ms=200)
    samples = list(range(1, 2401))
    for i in range(0, 2400, 800):
        ww.update(pcm(samples[i:i + 800]))
    scaled = [s / 32768.0 for s in samples]
    assert frame.frames[1:] == [[0.0] * 800 + scaled[:800], scaled[:1600], scaled[800:2400]]


def test_classifier_gets_last_29_frames(monkeypatch):
    ww, _, clf, _ = make(monkeypatch, [0.1] * 40, hop_ms=50)
    for _ in range(31):
        ww.update(pcm([0] * 800))
    seen = clf.speech2class.features
    assert len(seen) == 32  # warm-up + one per frame
    expected = [float(k) for k in range(3, 32) for _ in range(13)]  # frames 3..31
    assert seen[-1] == expected and len(expected) == 377


def test_short_history_is_padded_with_silence_frames(monkeypatch):
    ww, _, clf, _ = make(monkeypatch, [0.1], hop_ms=200)
    for _ in range(4):
        ww.update(pcm([0] * 800))
    features = clf.speech2class.features[-1]
    assert features == SILENCE * 25 + [float(k) for k in range(1, 5) for _ in range(13)]


def test_wake_word_found_once(monkeypatch):
    ww, _, _, _ = make(monkeypatch, [0.0, 1 - 1e-9, 1 - 1e-9, 0.0], hop_ms=200)
    chunk = pcm([0] * 3200)  # 200 ms: four frames, one score per update
    ww.update(chunk)
    assert not ww.found_wake_word()
    ww.update(chunk)
    assert not ww.found_wake_word()  # one active hop is not enough
    ww.update(chunk)
    assert ww.found_wake_word()
    assert not ww.found_wake_word()
    assert ww.tail == array("h", bytes(1600))  # audio cleared to the 800 silent samples
    assert ww.features == SILENCE * 29


def test_behaviour_per_second_is_kept(monkeypatch):
    assert [plugin.per_hop(4, h) for h in (50, 100, 200, 400)] == [4, 2, 1, 1]
    assert [plugin.per_hop(8, h) for h in (50, 100, 200, 400)] == [8, 4, 2, 1]
    for hop in (50, 200):
        fam = plugin.PreciseFamily({}, hop)
        assert fam.trigger.trigger_level == (3 if hop == 50 else 1)  # at least 2 active hops
        assert fam.trigger.lockout == (8 if hop == 50 else 2)


def test_hop_50_matches_original_flow(monkeypatch):
    rng = random.Random(3)
    raws = [rng.choice([0.0001, 0.001, 0.99, 0.999999]) for _ in range(300)]
    ww, _, _, _ = make(monkeypatch, raws, hop_ms=50)
    decoder = plugin.ThresholdDecoder(((6, 4),), 0.2)
    ref = OriginalTrigger(2048, 0.5, 3)
    for raw in raws:
        ww.update(pcm([0] * 800))
        expected = ref.update(decoder.decode(raw))
        assert ww.found_wake_word() == expected


def test_reset(monkeypatch):
    ww, _, _, _ = make(monkeypatch, [1 - 1e-9] * 5, hop_ms=200, trigger_level=3)
    ww.update(pcm([5] * 1600))  # two frames, no score yet
    assert ww.pending == 2 and ww.features != SILENCE * 29
    ww.trigger_flag = True
    ww.family.trigger.activation = 5
    ww.reset()
    assert ww.tail == array("h", bytes(1600)) and ww.features == SILENCE * 29
    assert ww.pending == 0
    assert ww.family.trigger.activation == 0
    assert not ww.found_wake_word()


def test_config(monkeypatch):
    ww, _, _, calls = make(monkeypatch, device="gpu", hop_ms=100, sensitivity=0.7, trigger_level=5)
    assert calls == [("frame.gguf", "gpu"), ("clf.gguf", "gpu")]
    assert ww.hop_frames == 2
    assert ww.family.trigger.sensitivity == 0.7
    assert ww.family.trigger.trigger_level == 2  # (5 + 1) * 50 / 100 - 1
    with pytest.raises(ValueError):
        plugin.LoomWakeWord("x", {"family": "nope"})


def test_default_models_are_downloaded_once(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    urls = []

    def fake_get(url, dest):
        urls.append(url)
        open(dest, "wb").write(b"gguf")

    monkeypatch.setattr(plugin.urllib.request, "urlretrieve", fake_get)
    _, _, calls = install(monkeypatch)
    plugin.LoomWakeWord("hey mycroft", {})
    _, _, calls = install(monkeypatch)
    plugin.LoomWakeWord("hey mycroft", {})
    repo, rev, frame_name, clf_name = plugin.DEFAULT_MODELS["precise"]
    assert urls == [f"https://huggingface.co/{repo}/resolve/{rev}/{n}" for n in (frame_name, clf_name)]
    base = tmp_path / "ovos-ww-plugin-loom" / rev
    assert calls[:2] == [(str(base / frame_name), "cpu"), (str(base / clf_name), "cpu")]
    assert (base / frame_name).read_bytes() == b"gguf"

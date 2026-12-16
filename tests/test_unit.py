import io
import os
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



def precise(monkeypatch, scores=(), **config):
    frame, clf, calls = install(monkeypatch, scores)
    config = {"family": "precise", "frame_model": "frame.gguf", "classifier_model": "clf.gguf", **config}
    return plugin.LoomWakeWord("hey mycroft", config), frame, clf, calls


def pcm(values):
    return struct.pack(f"<{len(values)}h", *values)


def install_files(monkeypatch, models):
    """Make loom load the fake in `models` that has the file name of the path."""
    calls = []

    def from_file(path, device):
        calls.append((Path(path).name, device))
        return models[Path(path).name]

    monkeypatch.setattr(plugin, "loom", SimpleNamespace(Model=SimpleNamespace(from_file=from_file)))
    return calls


def fake_hub(monkeypatch):
    """Answer each download with b"gguf" and return the list of requested URLs."""
    urls = []

    def urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(b"gguf")

    monkeypatch.setattr(plugin.urllib.request, "urlopen", urlopen)
    return urls


def probe_error(size):
    return RuntimeError(f"loom.run_subgraph: input tensor size mismatch. Expected {size} elements, got 1 elements from Lua")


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



# ---- Precise

def test_hop_scheduling(monkeypatch):
    ww, frame, clf, calls = precise(monkeypatch, [0.1] * 10, hop_ms=200)
    assert calls == [("frame.gguf", "cpu"), ("clf.gguf", "cpu")]
    assert ww.family.hop_frames == 4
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
    ww, frame, _, _ = precise(monkeypatch, [0.1] * 5, hop_ms=200)
    samples = list(range(1, 2401))
    for i in range(0, 2400, 800):
        ww.update(pcm(samples[i:i + 800]))
    scaled = [s / 32768.0 for s in samples]
    assert frame.frames[1:] == [[0.0] * 800 + scaled[:800], scaled[:1600], scaled[800:2400]]


def test_classifier_gets_last_29_frames(monkeypatch):
    ww, _, clf, _ = precise(monkeypatch, [0.1] * 40, hop_ms=50)
    for _ in range(31):
        ww.update(pcm([0] * 800))
    seen = clf.speech2class.features
    assert len(seen) == 32  # warm-up + one per frame
    expected = [float(k) for k in range(3, 32) for _ in range(13)]  # frames 3..31
    assert seen[-1] == expected and len(expected) == 377


def test_short_history_is_padded_with_silence_frames(monkeypatch):
    ww, _, clf, _ = precise(monkeypatch, [0.1], hop_ms=200)
    for _ in range(4):
        ww.update(pcm([0] * 800))
    features = clf.speech2class.features[-1]
    assert features == SILENCE * 25 + [float(k) for k in range(1, 5) for _ in range(13)]


def test_wake_word_found_once(monkeypatch):
    ww, _, _, _ = precise(monkeypatch, [0.0, 1 - 1e-9, 1 - 1e-9, 0.0], hop_ms=200)
    chunk = pcm([0] * 3200)  # 200 ms: four frames, one score per update
    ww.update(chunk)
    assert not ww.found_wake_word()
    ww.update(chunk)
    assert not ww.found_wake_word()  # one active hop is not enough
    ww.update(chunk)
    assert ww.found_wake_word()
    assert not ww.found_wake_word()
    assert ww.family.tail == array("h", bytes(1600))  # audio cleared to the 800 silent samples
    assert ww.family.features == SILENCE * 29


def test_behaviour_per_second_is_kept():
    assert [plugin.per_hop(4, h) for h in (50, 100, 200, 400)] == [4, 2, 1, 1]
    assert [plugin.per_hop(8, h) for h in (50, 100, 200, 400)] == [8, 4, 2, 1]
    for hop in (50, 200):
        trigger = TRIGGER_FAMILY(hop).trigger
        assert trigger.trigger_level == (3 if hop == 50 else 1)  # at least 2 active hops
        assert trigger.lockout == (8 if hop == 50 else 2)


def TRIGGER_FAMILY(hop):
    frame, clf = FakeFrameModel(), FakeClassifier([])
    return plugin.PreciseFamily("x", [frame, clf], {}, hop)


@pytest.mark.parametrize("hop_ms,hop_frames,need,lockout", [(10, 1, 4, 8), (25, 1, 4, 8), (50, 1, 4, 8),
                                                            (120, 2, 2, 4), (200, 4, 2, 2)])
def test_trigger_counts_follow_the_rounded_hop(monkeypatch, hop_ms, hop_frames, need, lockout):
    family = precise(monkeypatch, hop_ms=hop_ms)[0].family
    assert family.hop_frames == hop_frames
    assert (family.trigger.trigger_level + 1, family.trigger.lockout) == (need, lockout)


def test_hop_50_matches_original_flow(monkeypatch):
    rng = random.Random(3)
    raws = [rng.choice([0.0001, 0.001, 0.99, 0.999999]) for _ in range(300)]
    ww, _, _, _ = precise(monkeypatch, raws, hop_ms=50)
    decoder = plugin.ThresholdDecoder(((6, 4),), 0.2)
    ref = OriginalTrigger(2048, 0.5, 3)
    for raw in raws:
        ww.update(pcm([0] * 800))
        expected = ref.update(decoder.decode(raw))
        assert ww.found_wake_word() == expected


def test_precise_reset(monkeypatch):
    ww, _, _, _ = precise(monkeypatch, [1 - 1e-9] * 5, hop_ms=200, trigger_level=3)
    ww.update(pcm([5] * 1600))  # two frames, no score yet
    assert ww.family.pending == 2 and ww.family.features != SILENCE * 29
    ww.trigger_flag = True
    ww.family.trigger.activation = 5
    ww.reset()
    assert ww.family.tail == array("h", bytes(1600)) and ww.family.features == SILENCE * 29
    assert ww.family.pending == 0
    assert ww.family.trigger.activation == 0
    assert not ww.found_wake_word()


def test_precise_config(monkeypatch):
    ww, _, _, calls = precise(monkeypatch, device="gpu", hop_ms=100, sensitivity=0.7, trigger_level=5)
    assert calls == [("frame.gguf", "gpu"), ("clf.gguf", "gpu")]
    assert ww.family.hop_frames == 2
    assert ww.family.trigger.sensitivity == 0.7
    assert ww.family.trigger.trigger_level == 2  # (5 + 1) * 50 / 100 - 1


# ---- microWakeWord

WINDOW = 20000


class FakeMicro:
    """Returns scripted wake scores. The first full call is the warm-up: it is not recorded."""

    def __init__(self, scores=(), window=WINDOW):
        self.window = window
        self.scores = list(scores)
        self.windows = []
        self.calls = 0
        self.speech2class = self

    def infer(self, samples):
        if len(samples) != self.window:
            raise probe_error(self.window)
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(probabilities=[[1.0, 0.0]])
        self.windows.append(list(samples))
        p = self.scores.pop(0) if self.scores else 0.0
        return SimpleNamespace(probabilities=[[1 - p, p]])


def micro(monkeypatch, scores=(), name="okay_nabu", **config):
    model = FakeMicro(scores)
    calls = install_files(monkeypatch, {f"{name}.gguf": model})
    return plugin.LoomWakeWord("x", {"family": "microwakeword", "model": name,
                                     "model_file": f"{name}.gguf", **config}), model, calls


def test_micro_window_is_read_from_the_model(monkeypatch):
    ww, model, calls = micro(monkeypatch)
    assert calls == [("okay_nabu.gguf", "cpu")]
    assert ww.family.window == WINDOW
    assert model.windows == []  # the warm-up is not scored


def test_micro_scores_the_last_window_every_hop(monkeypatch):
    # hop_ms 30 = one 30 ms step = 480 samples
    ww, model, _ = micro(monkeypatch, [0.1] * 20, hop_ms=30)
    samples = list(range(1, 1981))
    for i in range(0, 1980, 700):  # chunks that do not divide the hop
        ww.update(pcm(samples[i:i + 700]))
    padded = [0.0] * (WINDOW - 480) + [s / 32768.0 for s in samples]
    assert len(model.windows) == 1980 // 480
    assert model.windows == [padded[k * 480:k * 480 + WINDOW] for k in range(4)]


def test_micro_averages_the_last_scores(monkeypatch):
    # cutoff 0.97, window 5 steps: the mean of the last 5 step scores
    scores = [1.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0]
    ww, _, _ = micro(monkeypatch, scores, hop_ms=30)
    assert ww.family.average == 5
    got = ww.family.feed(array("h", bytes(2 * 480 * 10)))
    means = [sum(scores[max(0, k - 4):k + 1]) / len(scores[max(0, k - 4):k + 1]) for k in range(10)]
    assert [round(m, 9) for m, _ in got] == [round(m, 9) for m in means]
    # mean 0.96 for k=4..8 stays below 0.97; k=9 has [1,1,1,1,1]
    assert [f for _, f in got] == [False] * 9 + [True]


def test_micro_needs_a_full_average_to_fire(monkeypatch):
    ww, _, _ = micro(monkeypatch, [1.0] * 5, hop_ms=30)
    got = ww.family.feed(array("h", bytes(2 * 480 * 5)))
    assert [f for _, f in got] == [False] * 4 + [True]


def test_micro_threshold_override(monkeypatch):
    ww, _, _ = micro(monkeypatch, [0.6] * 5, hop_ms=30, threshold=0.6)
    assert [f for _, f in ww.family.feed(array("h", bytes(2 * 480 * 5)))] == [False] * 4 + [True]


def test_micro_hop_scales_the_average(monkeypatch):
    # v2 step 30 ms: 90 ms = 3 steps, window 5 -> round(5/3) = 2
    ww, _, _ = micro(monkeypatch, hop_ms=90)
    assert (ww.family.hop, ww.family.average) == (1440, 2)
    # v1 step 20 ms: 90 ms = round(4.5) = 4 steps = 80 ms, window 10 -> round(10/4) = 2
    ww, _, _ = micro(monkeypatch, name="okay_nabu_v1", hop_ms=90)
    assert (ww.family.hop, ww.family.average) == (1280, 2)
    # a hop longer than the original window keeps one score
    ww, _, _ = micro(monkeypatch, hop_ms=400)
    assert ww.family.average == 1 and ww.family.hop == 480 * 13  # round(400 / 30) = 13 steps


def test_micro_hop_is_at_most_one_window(monkeypatch):
    ww, _, _ = micro(monkeypatch, hop_ms=2000)  # 32000 samples; the window has 20000
    assert ww.family.hop == 480 * 41  # the whole steps that fit in the window
    assert len(ww.family.feed(array("h", bytes(2 * 480 * 41 * 3)))) == 3


def test_micro_local_file_needs_its_parameters(monkeypatch):
    install_files(monkeypatch, {"my_word.gguf": FakeMicro()})
    config = {"family": "microwakeword", "model_file": "/m/my_word.gguf"}
    with pytest.raises(ValueError, match="'my_word' needs the settings step_ms, sliding_window and threshold"):
        plugin.LoomWakeWord("x", config)
    ww = plugin.LoomWakeWord("x", {**config, "step_ms": 20, "sliding_window": 8, "threshold": 0.7, "hop_ms": 40})
    assert (ww.family.hop, ww.family.average, ww.family.threshold) == (640, 4, 0.7)
    ww = plugin.LoomWakeWord("x", {**config, "step_ms": "20", "sliding_window": 8.0, "threshold": "0.7", "hop_ms": 40})
    assert (ww.family.hop, ww.family.average, ww.family.threshold) == (640, 4, 0.7)


def test_micro_found_once_then_cleared(monkeypatch):
    ww, model, _ = micro(monkeypatch, [1.0] * 8, hop_ms=30)
    ww.update(pcm([7] * 480 * 5))
    assert ww.found_wake_word() and not ww.found_wake_word()
    assert ww.family.buffer == array("h", bytes(2 * (WINDOW - 480)))
    assert len(ww.family.scores) == 0


def test_micro_vad_is_not_a_wake_word(monkeypatch):
    install_files(monkeypatch, {})
    with pytest.raises(ValueError, match="voice activity"):
        plugin.LoomWakeWord("x", {"family": "microwakeword", "model": "vad"})


# ---- openWakeWord

class FakeMel:
    """Call k (the silence call is 1) returns 256 values of k and records its input."""

    def __init__(self):
        self.inputs = []

    def embed(self, samples):
        self.inputs.append(list(samples))
        return [float(len(self.inputs))] * 256


class FakeEmbedder:
    def __init__(self):
        self.inputs = []

    def embed(self, mel):
        self.inputs.append(list(mel))
        return [float(len(self.inputs))] * 96


class FakeOwwClassifier:
    """Records every full call. With `warmup`, the first call returns no-wake and uses no script."""

    def __init__(self, embeddings, probabilities=(), warmup=True):
        self.embeddings = embeddings
        self.probabilities = list(probabilities)
        self.warmup = warmup
        self.inputs = []
        self.speech2class = self

    def infer(self, features):
        if len(features) != self.embeddings * 96:
            raise probe_error(self.embeddings * 96)
        self.inputs.append(list(features))
        if self.warmup and len(self.inputs) == 1:
            return SimpleNamespace(probabilities=[[1.0, 0.0]])
        p = self.probabilities.pop(0) if self.probabilities else [1.0, 0.0]
        return SimpleNamespace(probabilities=[p])


def oww(monkeypatch, probabilities=(), embeddings=16, name="hey_mycroft", verifier=None, **config):
    mel, embedder, clf = FakeMel(), FakeEmbedder(), FakeOwwClassifier(embeddings, probabilities)
    models = {"mel.gguf": mel, "emb.gguf": embedder, "clf.gguf": clf}
    paths = {"melspectrogram_model": "mel.gguf", "embedding_model": "emb.gguf",
             "classifier_model": "clf.gguf"}
    if verifier:
        models["ver.gguf"] = verifier
        paths["verifier_model"] = "ver.gguf"
    install_files(monkeypatch, models)
    ww = plugin.LoomWakeWord("x", {"family": "openwakeword", "model": name, **paths, **config})
    return ww, mel, embedder, clf


def test_oww_mel_gets_1280_new_and_480_previous_samples(monkeypatch):
    ww, mel, _, _ = oww(monkeypatch)
    assert mel.inputs == [[0.0] * 1760]  # silence call
    samples = list(range(1, 2561))
    ww.update(pcm(samples[:1000]))
    assert len(mel.inputs) == 1  # not enough for a chunk
    ww.update(pcm(samples[1000:]))
    # int16-range floats, not scaled
    assert mel.inputs[1:] == [[0.0] * 480 + [float(s) for s in samples[:1280]],
                              [float(s) for s in samples[800:2560]]]


def test_oww_embeds_the_last_76_mel_frames_once_per_chunk(monkeypatch):
    ww, mel, embedder, _ = oww(monkeypatch)
    assert embedder.inputs == [[1.0] * 2432]  # silence
    ww.update(pcm([0] * 1280 * 3))
    assert len(mel.inputs) == 4 and len(embedder.inputs) == 4
    # silence frames (value 1.0): 76 - 8 * 3 = 52, then the 3 chunks of 8 frames: 2.0, 3.0, 4.0
    assert embedder.inputs[3] == [1.0] * (52 * 32) + [2.0] * 256 + [3.0] * 256 + [4.0] * 256


def test_oww_classifier_gets_the_last_t_embeddings(monkeypatch):
    ww, _, _, clf = oww(monkeypatch, embeddings=16)
    ww.update(pcm([0] * 1280 * 20))
    # embedder call k (silence = 1) returns k: the 16 newest embeddings of 21 calls are 6..21
    assert clf.inputs[-1] == [float(k) for k in range(6, 22) for _ in range(96)]
    assert len(clf.inputs) == 1 + 20  # warm-up + one per chunk


def test_oww_t_follows_the_classifier(monkeypatch):
    ww, _, _, clf = oww(monkeypatch, embeddings=34, name="timer")
    assert ww.family.embeddings == 34
    ww.update(pcm([0] * 1280))
    assert len(clf.inputs[-1]) == 34 * 96


def test_oww_scores_and_triggers_at_the_threshold(monkeypatch):
    probs = [[0.5, 0.5], [0.51, 0.49], [0.3, 0.7]]
    ww, _, _, _ = oww(monkeypatch, probs)
    got = ww.family.feed(array("h", bytes(2 * 1280 * 3)))
    assert got == [(0.5, True), (0.49, False), (0.7, True)]
    ww, *_ = oww(monkeypatch, [[0.5, 0.4]], threshold=0.4)
    assert ww.family.feed(array("h", bytes(2 * 1280))) == [(0.4, True)]


def test_oww_multiclass_wake_score_is_the_strongest_class(monkeypatch):
    # 1 - p(none) is 0.6 here and would fire; no single class reaches 0.5.
    ww, _, _, _ = oww(monkeypatch, [[0.4, 0.3, 0.3], [0.2, 0.7, 0.1]], name="timer")
    assert ww.family.feed(array("h", bytes(2 * 1280 * 2))) == [(0.3, False), (0.7, True)]


def test_oww_verifier_rescores_high_primary_scores(monkeypatch):
    verifier = FakeOwwClassifier(16, [[0.9, 0.1], [0.2, 0.8]], warmup=False)
    ww, _, _, clf = oww(monkeypatch, [[0.4, 0.6], [0.9, 0.1], [0.4, 0.6]], name="hey_jarvis",
                        verifier=verifier)
    got = ww.family.feed(array("h", bytes(2 * 1280 * 3)))
    assert got == [(0.1, False), (0.1, False), (0.8, True)]
    assert len(verifier.inputs) == 2  # not called for the primary score 0.1
    assert verifier.inputs == [clf.inputs[1], clf.inputs[3]]  # the same input as the primary


def test_oww_hop_ms_scores_every_nth_chunk(monkeypatch):
    ww, _, embedder, clf = oww(monkeypatch, hop_ms=160)
    assert ww.family.hop_chunks == 2
    ww.update(pcm([0] * 1280 * 4))
    assert len(embedder.inputs) == 5  # the embedding runs on every chunk
    assert len(clf.inputs) == 1 + 2


def test_oww_found_once_then_cleared(monkeypatch):
    ww, _, _, _ = oww(monkeypatch, [[0.0, 1.0]])
    ww.update(pcm([9] * 1280))
    assert ww.found_wake_word() and not ww.found_wake_word()
    assert ww.family.pcm == array("h", bytes(960))
    assert ww.family.mel_buffer == [1.0] * 2432
    assert ww.family.embedding_buffer == [1.0] * (16 * 96)
    assert ww.family.pending == 0


# ---- models

def test_repo_names():
    P, M, O = plugin.PreciseFamily, plugin.MicroWakeWordFamily, plugin.OpenWakeWordFamily
    assert plugin.repo_name(P, "hey_mycroft") == "precise-hey-mycroft-loom"
    assert plugin.repo_name(P, "athena-en-0.3.0-20190801-eltocino") == "precise-athena-en-0-3-0-20190801-eltocino-loom"
    assert plugin.repo_name(M, "okay_nabu_v1") == "microwakeword-okay-nabu-v1-loom"
    assert plugin.repo_name(O, "hey_rhasspy") == "openwakeword-hey-rhasspy-loom"


def test_every_model_has_a_pinned_revision():
    assert len(plugin.PreciseFamily.revisions) == 7
    assert len(plugin.MicroWakeWordFamily.revisions) == 11  # 12 repos, without vad
    assert len(plugin.OpenWakeWordFamily.revisions) == 6
    for family in plugin.FAMILIES.values():
        assert family.default_model in family.revisions
        assert all(len(sha) == 40 for sha in family.revisions.values())


def test_family_files():
    assert plugin.PreciseFamily.files("jarvis") == [("frame_model", "precise_frame.gguf"),
                                                    ("classifier_model", "jarvis_classifier.gguf")]
    assert plugin.MicroWakeWordFamily.files("alexa_v1") == [("model_file", "alexa_v1.gguf")]
    assert [f for _, f in plugin.OpenWakeWordFamily.files("weather")] == [
        "oww_melspectrogram_1760.gguf", "oww_embedding_76x32.gguf", "weather.gguf"]
    assert plugin.OpenWakeWordFamily.files("hey_jarvis")[3] == ("verifier_model", "hey_jarvis_verifier.gguf")


def test_default_models_are_downloaded_once(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    urls = fake_hub(monkeypatch)
    for _ in range(2):
        models = {"precise_frame.gguf": FakeFrameModel(), "hey_mycroft_classifier.gguf": FakeClassifier([])}
        calls = install_files(monkeypatch, models)
        plugin.LoomWakeWord("hey mycroft", {})
    sha = plugin.PreciseFamily.revisions["hey_mycroft"]
    base = "https://huggingface.co/OpenVoiceOS-Model-Exports/precise-hey-mycroft-loom/resolve/" + sha
    assert urls == [f"{base}/precise_frame.gguf", f"{base}/hey_mycroft_classifier.gguf"]
    cache = tmp_path / "ovos-ww-plugin-loom" / "precise-hey-mycroft-loom" / sha
    assert (cache / "precise_frame.gguf").read_bytes() == b"gguf"
    assert sorted(f.name for f in cache.iterdir()) == ["hey_mycroft_classifier.gguf", "precise_frame.gguf"]
    assert calls == [("precise_frame.gguf", "cpu"), ("hey_mycroft_classifier.gguf", "cpu")]


def test_downloads_follow_family_model_and_revision(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    urls = fake_hub(monkeypatch)
    install_files(monkeypatch, {"okay_nabu_v1.gguf": FakeMicro()})
    plugin.LoomWakeWord("x", {"family": "microwakeword", "model": "okay_nabu_v1", "revision": "abc"})
    assert urls == ["https://huggingface.co/OpenVoiceOS-Model-Exports/microwakeword-okay-nabu-v1-loom"
                    "/resolve/abc/okay_nabu_v1.gguf"]
    sha = plugin.MicroWakeWordFamily.revisions["okay_nabu"]
    urls.clear()
    install_files(monkeypatch, {"okay_nabu.gguf": FakeMicro()})
    plugin.LoomWakeWord("x", {"family": "microwakeword"})  # default model
    assert urls[0].endswith(f"microwakeword-okay-nabu-loom/resolve/{sha}/okay_nabu.gguf")


def test_model_url_from_another_plugin_selects_the_model_by_name(monkeypatch, tmp_path):
    # the OVOS default hotword config gives the precise-lite model URL
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    urls = fake_hub(monkeypatch)
    install_files(monkeypatch, {"precise_frame.gguf": FakeFrameModel(),
                                "hey_mycroft_classifier.gguf": FakeClassifier([])})
    url = "https://github.com/OpenVoiceOS/precise-lite-models/raw/master/wakewords/en/hey_mycroft.onnx"
    plugin.LoomWakeWord("hey mycroft", {"family": "precise", "model": url})
    assert urls[1].endswith("/precise-hey-mycroft-loom/resolve/"
                            f"{plugin.PreciseFamily.revisions['hey_mycroft']}/hey_mycroft_classifier.gguf")


def test_unknown_family_and_model(monkeypatch):
    with pytest.raises(ValueError, match="unknown family"):
        plugin.LoomWakeWord("x", {"family": "nope"})
    with pytest.raises(ValueError, match="unknown openwakeword model"):
        plugin.LoomWakeWord("x", {"family": "openwakeword", "model": "nope"})


@pytest.mark.parametrize("before", [None, "6"])
@pytest.mark.parametrize("config,expected", [({}, "1"), ({"threads": 2}, "2")])
def test_threads_apply_to_the_models_of_the_plugin_only(monkeypatch, before, config, expected):
    if before is None:
        monkeypatch.delenv("LOOM_N_THREADS", raising=False)
    else:
        monkeypatch.setenv("LOOM_N_THREADS", before)
    seen = []
    models = {"frame.gguf": FakeFrameModel(), "clf.gguf": FakeClassifier([])}

    def from_file(path, device):
        seen.append(os.environ["LOOM_N_THREADS"])
        return models[path]

    monkeypatch.setattr(plugin, "loom", SimpleNamespace(Model=SimpleNamespace(from_file=from_file)))
    plugin.LoomWakeWord("x", {"frame_model": "frame.gguf", "classifier_model": "clf.gguf", **config})
    assert seen == [expected] * 2
    assert os.environ.get("LOOM_N_THREADS") == before

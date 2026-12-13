"""Real models from Hugging Face. Runs only with LOOM_WW_REAL=1 and loom-py-rt installed.

Each reference feeds the GGUF files directly, the way the export parity scripts do,
and does not use the family classes.
"""
import os
import wave
from array import array
from pathlib import Path

import pytest

loom = pytest.importorskip("loom")
pytestmark = pytest.mark.skipif(os.environ.get("LOOM_WW_REAL") != "1", reason="LOOM_WW_REAL is not 1")

import ovos_ww_plugin_loom as plugin
from ovos_ww_plugin_loom import revisions

DATA = Path(__file__).parent / "data"
SILENCE_S = 3  # seconds of digital silence around a clip
EPS = 1e-4


def clip(name):
    with wave.open(str(DATA / f"{name}.wav")) as w:
        assert w.getframerate() == 16000
        samples = array("h")
        samples.frombytes(w.readframes(w.getnframes()))
    pad = array("h", bytes(2 * 16000 * SILENCE_S))
    return pad + samples + pad


def stream(ww, samples, chunk=800):
    """Feed the family in 50 ms chunks. Returns its (score, fired) pairs."""
    out = []
    for i in range(0, len(samples), chunk):
        out += ww.family.feed(samples[i:i + chunk])
    return out


def path(family, name, file_name):
    return plugin.download_model(plugin.repo_name(family, name), family.revisions[name], file_name)


def load(family, name, file_name):
    return loom.Model.from_file(str(path(family, name, file_name)), "cpu")


def test_precise_matches_the_full_window_graph():
    family = plugin.PreciseFamily
    full = load(family, "hey_mycroft", "hey_mycroft_fullwindow.gguf")
    decoder = plugin.ThresholdDecoder(family.decoder_mu_stds, family.decoder_center)
    ww = plugin.LoomWakeWord("x", {"family": "precise", "model": "hey_mycroft", "hop_ms": 50})
    samples = clip("hey_mycroft_espeak")
    out = stream(ww, samples)
    assert len(out) == len(samples) // 800
    for i, (score, _) in enumerate(out):
        end = 800 * (i + 1)
        window = [s / 32768.0 for s in samples[max(0, end - 24000):end]]
        window = [0.0] * (24000 - len(window)) + window
        raw = full.speech2class.infer(window).probability("wake")[0]
        assert abs(score - decoder.decode(raw)) < EPS, i
    assert any(fired for _, fired in out)


def mww_reference(model, samples, window, hop, average):
    padded = [0.0] * (window - hop) + [s / 32768.0 for s in samples]
    raw = [model.speech2class.infer(padded[i:i + window]).probabilities[0][1]
           for i in range(0, len(padded) - window + 1, hop)]
    return [sum(raw[max(0, k - average + 1):k + 1]) / len(raw[max(0, k - average + 1):k + 1])
            for k in range(len(raw))]


@pytest.mark.parametrize("name,step_ms,window", [("okay_nabu", 30, 27520), ("okay_nabu_v1", 20, 31520)])
def test_microwakeword_matches_the_graph(name, step_ms, window):
    family = plugin.MicroWakeWordFamily
    model = load(family, name, f"{name}.gguf")
    ww = plugin.LoomWakeWord("x", {"family": "microwakeword", "model": name, "hop_ms": step_ms})
    assert ww.family.window == window
    assert revisions.MICROWAKEWORD[name][1] == step_ms
    samples = clip("okay_nabu")
    out = stream(ww, samples)
    hop = step_ms * 16
    expected = mww_reference(model, samples, window, hop, ww.family.average)
    assert len(out) == len(expected)
    assert max(abs(a[0] - b) for a, b in zip(out, expected)) < EPS
    if name == "okay_nabu":
        assert any(fired for _, fired in out)
        assert not any(fired for _, fired in stream(
            plugin.LoomWakeWord("x", {"family": "microwakeword", "model": name, "hop_ms": step_ms}),
            array("h", bytes(2 * 32000))))


def oww_reference(models, samples, embeddings):
    mel, emb, clf, verifier = models
    x = [0.0] * 480 + [float(s) for s in samples]
    frames, feats, scores = [], [], []
    for i in range(0, len(x) - 1760 + 1, 1280):
        frames += mel.embed(x[i:i + 1760])
        if len(frames) >= 76 * 32:
            feats += emb.embed(frames[-76 * 32:])
            if len(feats) >= embeddings * 96:
                p = clf.speech2class.infer(feats[-embeddings * 96:]).probabilities[0]
                if verifier and p[1] >= 0.5:
                    p = verifier.speech2class.infer(feats[-embeddings * 96:]).probabilities[0]
                scores.append(1 - p[0] if len(p) > 2 else p[1])
    return scores


@pytest.mark.parametrize("name,embeddings,wav", [("hey_jarvis", 16, "hey_jarvis"), ("alexa", 16, "alexa"),
                                                 ("timer", 34, "hey_jarvis"), ("weather", 22, "alexa")])
def test_openwakeword_matches_the_graphs(name, embeddings, wav):
    family = plugin.OpenWakeWordFamily
    models = [load(family, name, f) for _, f in family.files(name)]
    models += [None] * (4 - len(models))
    ww = plugin.LoomWakeWord("x", {"family": "openwakeword", "model": name})
    assert ww.family.embeddings == embeddings
    samples = clip(wav)
    out = stream(ww, samples)
    expected = oww_reference(models, samples, embeddings)
    # The reference scores once 76 mel frames (10 chunks) and T embeddings exist.
    skip = len(out) - len(expected)
    assert skip == embeddings + 8
    got = [s for s, _ in out][skip:]
    assert max(abs(a - b) for a, b in zip(got, expected)) < EPS
    if name in ("hey_jarvis", "alexa"):
        assert any(fired for _, fired in out)

import os
import urllib.request
from array import array
from pathlib import Path
from math import exp, log, pi, sqrt
from typing import Any, Dict, Optional, Tuple

from ovos_plugin_manager.templates.hotwords import HotWordEngine

try:
    import loom
except ImportError:  # the tests run with a fake model
    loom = None

SAMPLE_RATE = 16000
CHUNK_MS = 50  # chunk rate that the Precise trigger counts assume


class ThresholdDecoder:
    """Maps the raw network output to a near-linear probability.

    It models the logit of the output as a normal distribution and uses the
    cumulative distribution to spread the values. Same maths as Mycroft Precise.
    """

    def __init__(self, mu_stds: Tuple[Tuple[float, float], ...], center=0.5,
                 resolution=200, min_z=-4, max_z=4):
        self.min_out = int(min(mu + min_z * std for mu, std in mu_stds))
        self.max_out = int(max(mu + max_z * std for mu, std in mu_stds))
        self.out_range = self.max_out - self.min_out
        self.center = center
        count = resolution * self.out_range
        step = (self.max_out - self.min_out) / (count - 1)
        total, self.cd = 0.0, []
        for i in range(count):
            x = self.min_out + i * step
            total += sum(self.pdf(x, mu, std) for mu, std in mu_stds) / (resolution * len(mu_stds))
            self.cd.append(total)

    @staticmethod
    def asigmoid(x: float) -> float:
        return -log(1 / x - 1)

    @staticmethod
    def pdf(x: float, mu: float, std: float) -> float:
        if std == 0:
            return 0.0
        return (1.0 / (std * sqrt(2 * pi))) * exp(-(x - mu) ** 2 / (2 * std ** 2))

    def decode(self, raw_output: float) -> float:
        if raw_output == 1.0 or raw_output == 0.0:
            return raw_output
        if self.out_range == 0:
            cp = int(raw_output > self.min_out)
        else:
            ratio = (self.asigmoid(raw_output) - self.min_out) / self.out_range
            ratio = min(max(ratio, 0.0), 1.0)
            cp = self.cd[int(ratio * (len(self.cd) - 1) + 0.5)]
        if cp < self.center:
            return 0.5 * cp / self.center
        return 0.5 + 0.5 * (cp - self.center) / (1 - self.center)


class TriggerDetector:
    """Turns a score sequence into one activation per wake word.

    A score above `1 - sensitivity` counts as active. The detector fires on the
    update after `trigger_level` active updates, then stays quiet for `lockout`
    updates. Quiet updates lower the count by one.
    """

    def __init__(self, sensitivity=0.5, trigger_level=3, lockout=8):
        self.sensitivity = sensitivity
        self.trigger_level = trigger_level
        self.lockout = lockout
        self.activation = 0

    def update(self, prob: float) -> bool:
        chunk_activated = prob > 1.0 - self.sensitivity
        if chunk_activated or self.activation < 0:
            self.activation += 1
            has_activated = self.activation > self.trigger_level
            if has_activated or chunk_activated and self.activation < 0:
                self.activation = -self.lockout
            if has_activated:
                return True
        elif self.activation > 0:
            self.activation -= 1
        return False


def per_hop(count: float, hop_ms: int) -> int:
    """Convert a count of 50 ms updates to a count of `hop_ms` updates (at least 1)."""
    return max(1, round(count * CHUNK_MS / hop_ms))


class PreciseFamily:
    """Mycroft Precise-lite model as two loom graphs.

    The frame graph maps 1600 samples to 13 MFCC values. The classifier maps
    the last 29 frames (1.5 s, hop 800 samples) to one sigmoid score.
    Each new 800 samples cost one frame call, not a full window.
    """

    frame_samples = 1600
    frame_hop = 800
    frames = 29
    label = "wake"
    decoder_center = 0.2
    decoder_mu_stds = ((6, 4),)

    def __init__(self, config: Dict[str, Any], hop_ms: int):
        sensitivity = float(config.get("sensitivity", 0.5))
        trigger_level = int(config.get("trigger_level", 3))
        # The original needs trigger_level + 1 active 50 ms updates, then locks out 8 updates.
        # The same durations in hop_ms updates keep the behaviour per second.
        self.decoder = ThresholdDecoder(self.decoder_mu_stds, self.decoder_center)
        # At least 2 active updates, so one false score cannot trigger.
        need = max(2, per_hop(trigger_level + 1, hop_ms))
        self.trigger = TriggerDetector(sensitivity=sensitivity,
                                       trigger_level=need - 1,
                                       lockout=per_hop(8, hop_ms))

    def score(self, classifier, features: list) -> float:
        raw = classifier.speech2class.infer(features).probability(self.label)[0]
        return self.decoder.decode(raw)

    def reset(self):
        self.trigger.activation = 0


FAMILIES = {"precise": PreciseFamily}

# Default models per family: Hugging Face repo, pinned revision, frame and classifier file names.
DEFAULT_MODELS = {
    "precise": ("OpenVoiceOS/precise-hey-mycroft-loom",
                "25270a45a834169c341697a4e4a22d33d75cbd58",
                "hey_mycroft_frame.gguf", "hey_mycroft_classifier.gguf"),
}


def download_model(repo: str, revision: str, name: str) -> Path:
    """Download one model file to the cache, once."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = base / "ovos-ww-plugin-loom" / revision / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


class LoomWakeWord(HotWordEngine):
    """Wake word detection with loom models.

    Each 800 new samples give one feature frame. Every `hop_ms` the plugin
    scores the last 29 frames.
    """

    def __init__(self, key_phrase="hey mycroft", config: Optional[Dict[str, Any]] = None):
        super().__init__(key_phrase, config)
        family = self.config.get("family", "precise")
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}, expected one of {sorted(FAMILIES)}")
        repo, revision, frame_name, classifier_name = DEFAULT_MODELS[family]
        frame_path = self.config.get("frame_model") or download_model(repo, revision, frame_name)
        classifier_path = (self.config.get("classifier_model")
                           or download_model(repo, revision, classifier_name))
        self.hop_ms = int(self.config.get("hop_ms", 200))
        self.hop_frames = max(1, round(SAMPLE_RATE * self.hop_ms / 1000 / PreciseFamily.frame_hop))
        self.family = FAMILIES[family](self.config, self.hop_ms)
        device = self.config.get("device", "cpu")
        self.frame_model = loom.Model.from_file(str(frame_path), device)
        self.classifier = loom.Model.from_file(str(classifier_path), device)
        # The full-window graph pads short history with silence: the same frame.
        self.silence = self.frame_model.embed([0.0] * self.family.frame_samples)
        self.classifier.speech2class.infer(self.silence * self.family.frames)  # warm-up
        self.reset()

    def update(self, chunk: bytes):
        self.tail.frombytes(chunk)
        while len(self.tail) >= self.family.frame_samples:
            frame = [s / 32768.0 for s in self.tail[:self.family.frame_samples]]
            del self.tail[:self.family.frame_hop]
            self.features.extend(self.frame_model.embed(frame))
            del self.features[:-13 * self.family.frames]
            self.pending += 1
            if self.pending >= self.hop_frames:
                self.pending = 0
                if self.family.trigger.update(self.family.score(self.classifier, self.features)):
                    self.trigger_flag = True

    def found_wake_word(self) -> bool:
        found, self.trigger_flag = self.trigger_flag, False
        if found:
            self.clear_audio()
        return found

    def clear_audio(self):
        # Start with 800 silent samples, so the first frame aligns like the full window.
        self.tail = array("h", bytes(2 * self.family.frame_hop))
        self.features = self.silence * self.family.frames
        self.pending = 0

    def reset(self):
        self.clear_audio()
        self.trigger_flag = False
        self.family.reset()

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
    """Mycroft Precise-lite model: one 1.5 s window in, one sigmoid score out."""

    window_samples = 24000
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

    def score(self, model, samples: list) -> float:
        raw = model.speech2class.infer(samples).probability(self.label)[0]
        return self.decoder.decode(raw)

    def reset(self):
        self.trigger.activation = 0


FAMILIES = {"precise": PreciseFamily}

# Default model per family: Hugging Face repo, pinned revision, file name.
DEFAULT_MODELS = {
    "precise": ("OpenVoiceOS/precise-hey-mycroft-loom",
                "61a595e342c4fe22f79e232a67f906abba478b03", "hey_mycroft.gguf"),
}


def download_model(family: str) -> Path:
    """Download the default model of a family to the cache, once."""
    repo, revision, name = DEFAULT_MODELS[family]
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
    """Wake word detection with a loom model.

    The plugin keeps the last window of audio and scores it every `hop_ms`.
    """

    def __init__(self, key_phrase="hey mycroft", config: Optional[Dict[str, Any]] = None):
        super().__init__(key_phrase, config)
        family = self.config.get("family", "precise")
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}, expected one of {sorted(FAMILIES)}")
        path = self.config.get("model") or download_model(family)
        self.hop_ms = int(self.config.get("hop_ms", 200))
        self.hop_samples = SAMPLE_RATE * self.hop_ms // 1000
        self.family = FAMILIES[family](self.config, self.hop_ms)
        self.model = loom.Model.from_file(str(path), self.config.get("device", "cpu"))
        self.model.speech2class.infer([0.0] * self.family.window_samples)  # warm-up
        self.ring = array("h")
        self.pending = 0
        self.trigger_flag = False

    def update(self, chunk: bytes):
        samples = array("h")
        samples.frombytes(chunk)
        self.ring.extend(samples)
        del self.ring[:-self.family.window_samples]
        self.pending += len(samples)
        if self.pending < self.hop_samples:
            return
        self.pending = 0
        window = [0.0] * (self.family.window_samples - len(self.ring))
        window.extend(s / 32768.0 for s in self.ring)
        if self.family.trigger.update(self.family.score(self.model, window)):
            self.trigger_flag = True

    def found_wake_word(self) -> bool:
        found, self.trigger_flag = self.trigger_flag, False
        if found:
            self.ring = array("h")
            self.pending = 0
        return found

    def reset(self):
        self.ring = array("h")
        self.pending = 0
        self.trigger_flag = False
        self.family.reset()

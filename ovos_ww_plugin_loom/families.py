import re
from array import array
from collections import deque
from math import exp, log, pi, sqrt
from typing import Any, Dict, List, Tuple

from ovos_ww_plugin_loom import revisions

SAMPLE_RATE = 16000
CHUNK_MS = 50  # length of one step of `trigger_level` and of the Precise lockout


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


def input_size(model) -> int:
    """Element count of the model input, read from the size-mismatch error of an empty call."""
    try:
        model.speech2class.infer([0.0])
    except Exception as error:
        return int(re.search(r"Expected (\d+) elements", str(error)).group(1))
    raise ValueError("the model accepted a 1-element input")


class PreciseFamily:
    """Mycroft Precise-lite model as two loom graphs.

    The frame graph maps 1600 samples to 13 MFCC values. The classifier maps
    the last 29 frames (1.5 s, hop 800 samples) to one sigmoid score.
    Each new 800 samples cost one frame call, not a full window.
    """

    repo_prefix = "precise"
    default_model = "hey_mycroft"
    default_hop_ms = 200
    revisions = revisions.PRECISE
    frame_samples = 1600
    frame_hop = 800
    frames = 29
    label = "wake"
    decoder_center = 0.2
    decoder_mu_stds = ((6, 4),)

    @staticmethod
    def files(name: str) -> List[Tuple[str, str]]:
        return [("frame_model", "precise_frame.gguf"), ("classifier_model", f"{name}_classifier.gguf")]

    def __init__(self, name: str, models: list, config: Dict[str, Any], hop_ms: int):
        self.frame_model, self.classifier = models
        self.hop_frames = max(1, round(SAMPLE_RATE * hop_ms / 1000 / self.frame_hop))
        sensitivity = float(config.get("sensitivity", 0.5))
        trigger_level = int(config.get("trigger_level", 3))
        # trigger_level + 1 active steps of 50 ms fire the trigger, and the lockout is 8 steps.
        # Both are durations, so the counts follow the real hop: hop_ms rounded to whole frames.
        hop_ms = self.hop_frames * CHUNK_MS
        self.decoder = ThresholdDecoder(self.decoder_mu_stds, self.decoder_center)
        # At least 2 active updates, so one false score cannot trigger.
        need = max(2, per_hop(trigger_level + 1, hop_ms))
        self.trigger = TriggerDetector(sensitivity=sensitivity,
                                       trigger_level=need - 1,
                                       lockout=per_hop(8, hop_ms))
        # The full-window graph pads short history with silence: the same frame.
        self.silence = self.frame_model.embed([0.0] * self.frame_samples)
        self.classifier.speech2class.infer(self.silence * self.frames)  # warm-up
        self.clear()

    def score(self, features: list) -> float:
        raw = self.classifier.speech2class.infer(features).probability(self.label)[0]
        return self.decoder.decode(raw)

    def feed(self, samples: array) -> List[Tuple[float, bool]]:
        """Add 16-bit samples. Returns one (score, fired) pair per scored hop."""
        results = []
        self.tail.extend(samples)
        while len(self.tail) >= self.frame_samples:
            frame = [s / 32768.0 for s in self.tail[:self.frame_samples]]
            del self.tail[:self.frame_hop]
            self.features.extend(self.frame_model.embed(frame))
            del self.features[:-13 * self.frames]
            self.pending += 1
            if self.pending >= self.hop_frames:
                self.pending = 0
                score = self.score(self.features)
                results.append((score, self.trigger.update(score)))
        return results

    def clear(self):
        # Start with 800 silent samples, so the first frame aligns like the full window.
        self.tail = array("h", bytes(2 * self.frame_hop))
        self.features = self.silence * self.frames
        self.pending = 0

    def reset(self):
        self.clear()
        self.trigger.activation = 0


class MicroWakeWordFamily:
    """microWakeWord model as one loom graph.

    The graph maps a fixed window of 16 kHz samples (float, -1 to 1) to
    [not-wake, wake]. The original runs one step every 20 ms (v1) or 30 ms (v2)
    and averages the last `sliding_window` step scores. The plugin scores every
    `hop_ms`, rounded to whole steps, and averages the last
    round(sliding_window / steps_per_hop) scores (at least 1), which spans
    about the same time. It fires when a full average is at least the cutoff.
    """

    repo_prefix = "microwakeword"
    default_model = "okay_nabu"
    default_hop_ms = 90
    revisions = {name: row[0] for name, row in revisions.MICROWAKEWORD.items()}

    @staticmethod
    def files(name: str) -> List[Tuple[str, str]]:
        if name == "vad":
            raise ValueError("microwakeword 'vad' is a voice activity detector, not a wake word")
        return [("model_file", f"{name}.gguf")]

    def __init__(self, name: str, models: list, config: Dict[str, Any], hop_ms: int):
        (self.model,) = models
        _, step_ms, cutoff, window = revisions.MICROWAKEWORD.get(name, (None,) * 4)
        step_ms = config.get("step_ms", step_ms)
        window = config.get("sliding_window", window)
        cutoff = config.get("threshold", cutoff)
        if None in (step_ms, window, cutoff):
            raise ValueError(f"the microWakeWord file {name!r} needs the settings step_ms, sliding_window and threshold")
        step_ms, window = int(step_ms), int(window)
        self.window = input_size(self.model)
        step = step_ms * SAMPLE_RATE // 1000
        steps = min(max(1, round(hop_ms / step_ms)), self.window // step)  # no gap between two windows
        self.hop = steps * step
        self.threshold = float(cutoff)
        self.average = max(1, round(window / steps))
        self.model.speech2class.infer([0.0] * self.window)  # warm-up
        self.clear()

    def feed(self, samples: array) -> List[Tuple[float, bool]]:
        results = []
        self.buffer.extend(samples)
        while len(self.buffer) >= self.window:
            window = [s / 32768.0 for s in self.buffer[:self.window]]
            del self.buffer[:self.hop]
            self.scores.append(self.model.speech2class.infer(window).probabilities[0][1])
            mean = sum(self.scores) / len(self.scores)
            results.append((mean, len(self.scores) == self.average and mean >= self.threshold))
        return results

    def clear(self):
        # The first window ends after one hop of new audio; older audio is silence.
        self.buffer = array("h", bytes(2 * (self.window - self.hop)))
        self.scores = deque(maxlen=self.average)

    reset = clear


class OpenWakeWordFamily:
    """openWakeWord model as three loom graphs.

    Each 1280 new samples (int16-range floats) and the 480 before them go
    through the mel graph once: 8 frames of 32 values. The last 76 mel frames
    go through the embedding graph: 96 values per 8 new frames. The classifier
    scores the last T embeddings, with T from its input size. A model with more
    than two classes has the class `none` first, so its wake score is the
    highest probability of the other classes. The hey_jarvis model has a verifier that rescores a primary
    score of 0.5 or more.
    """

    repo_prefix = "openwakeword"
    default_model = "hey_mycroft"
    default_hop_ms = 80
    revisions = revisions.OPENWAKEWORD
    chunk = 1280
    context = 480
    mel_frames = 76
    mel_width = 32
    embedding_width = 96

    @staticmethod
    def files(name: str) -> List[Tuple[str, str]]:
        files = [("melspectrogram_model", "oww_melspectrogram_1760.gguf"),
                 ("embedding_model", "oww_embedding_76x32.gguf"),
                 ("classifier_model", f"{name}.gguf")]
        if name == "hey_jarvis":
            files.append(("verifier_model", "hey_jarvis_verifier.gguf"))
        return files

    def __init__(self, name: str, models: list, config: Dict[str, Any], hop_ms: int):
        self.mel, self.embedder, self.classifier, *verifier = models
        self.verifier = verifier[0] if verifier else None
        self.threshold = float(config.get("threshold", 0.5))
        self.hop_chunks = max(1, round(hop_ms * SAMPLE_RATE / 1000 / self.chunk))
        self.embeddings = input_size(self.classifier) // self.embedding_width
        # State of a stream of silence, so a score never waits for the buffers to fill.
        silent_mel = self.mel.embed([0.0] * (self.chunk + self.context))
        self.silent_mel = (silent_mel * self.mel_frames)[-self.mel_frames * self.mel_width:]
        self.silent_embedding = self.embedder.embed(self.silent_mel)
        self.classifier.speech2class.infer(self.silent_embedding * self.embeddings)  # warm-up
        self.clear()

    def score(self, features: list) -> float:
        probabilities = self.classifier.speech2class.infer(features).probabilities[0]
        if self.verifier and probabilities[1] >= 0.5:
            probabilities = self.verifier.speech2class.infer(features).probabilities[0]
        return max(probabilities[1:])  # the strongest non-background class, as openWakeWord reports each class

    def feed(self, samples: array) -> List[Tuple[float, bool]]:
        results = []
        self.pcm.extend(samples)
        size = self.chunk + self.context
        while len(self.pcm) >= size:
            mel = self.mel.embed([float(s) for s in self.pcm[:size]])
            del self.pcm[:self.chunk]
            self.mel_buffer.extend(mel)
            del self.mel_buffer[:-self.mel_frames * self.mel_width]
            self.embedding_buffer.extend(self.embedder.embed(self.mel_buffer))
            del self.embedding_buffer[:-self.embeddings * self.embedding_width]
            self.pending += 1
            if self.pending >= self.hop_chunks:
                self.pending = 0
                score = self.score(self.embedding_buffer)
                results.append((score, score >= self.threshold))
        return results

    def clear(self):
        self.pcm = array("h", bytes(2 * self.context))
        self.mel_buffer = list(self.silent_mel)
        self.embedding_buffer = self.silent_embedding * self.embeddings
        self.pending = 0

    reset = clear


FAMILIES = {"precise": PreciseFamily, "microwakeword": MicroWakeWordFamily,
            "openwakeword": OpenWakeWordFamily}

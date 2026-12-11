"""OVOS wake word plugin: WakeHuBERT tiny features from loom, scored by a wakeforge GRU head."""
import os
import urllib.request

import loom
import numpy as np
from ovos_plugin_manager.templates.hotwords import HotWordEngine
from ovos_utils.log import LOG
from ovos_utils.xdg_utils import xdg_data_home

from ovos_ww_plugin_loom.head import GRUHead

HEADS_REPO = "OpenVoiceOS/wakehubert-wakewords"
FEATURIZER_REPO = "loom-ai-org/wakehubert-tiny-loom"
FEATURIZER_FILE = "wakehubert-tiny-f32.gguf"


def _download_head(name: str) -> str:
    """Path of a head ONNX file: a local path, a URL, or a model name from HEADS_REPO."""
    if os.path.isfile(name):
        return name
    if not name.startswith("http"):
        name = f"https://huggingface.co/{HEADS_REPO}/resolve/main/models/{name}.onnx"
    path = os.path.join(xdg_data_home(), "ovos-ww-plugin-loom", os.path.basename(name))
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        LOG.info(f"downloading {name}")
        urllib.request.urlretrieve(name, path + ".part")
        os.replace(path + ".part", path)
    return path


class LoomWakeWordPlugin(HotWordEngine):
    """Config keys (all optional):

    model: head name in OpenVoiceOS/wakehubert-wakewords, a URL or a path
           (default: wakehubert_<key_phrase>_streaming)
    featurizer_repo, featurizer_file: the WakeHuBERT GGUF
    threshold: probability for a detection (default: the head's default_threshold)
    hop_frames: score the window each N new 20 ms frames (default 4)
    trigger_level: consecutive scores over the threshold for a detection (default 1)
    push_ms: audio to collect before each push to the featurizer (default 1000). Each push
             runs the featurizer over its 2.44 s receptive field, so short pushes cost more CPU.
    """

    def __init__(self, key_phrase="hey mycroft", config=None):
        super().__init__(key_phrase, config)
        model = self.config.get("model") or f"wakehubert_{self.key_phrase.replace(' ', '_')}_streaming"
        self.head = GRUHead(_download_head(model))
        self.threshold = float(self.config.get("threshold", self.head.threshold))
        self.hop = int(self.config.get("hop_frames", 4))
        self.trigger_level = int(self.config.get("trigger_level", 1))
        featurizer = loom.download(self.config.get("featurizer_repo", FEATURIZER_REPO),
                                   self.config.get("featurizer_file", FEATURIZER_FILE))
        self.featurizer = loom.Model.from_file(str(featurizer), device="cpu")
        self.stream = self.featurizer.speech2embeddings.stream()
        self.push_samples = int(self.config.get("push_ms", 1000)) * 16
        self.pending = []
        self.pending_samples = 0
        self.new_frames = 0
        self.hits = 0
        self.found = False
        self.last_score = 0.0

    def update(self, chunk: bytes):
        self.pending.append(np.frombuffer(chunk, "<i2"))
        self.pending_samples += len(self.pending[-1])
        if self.pending_samples < self.push_samples:
            return
        audio = np.concatenate(self.pending).astype(np.float32) / 32768.0
        self.pending, self.pending_samples = [], 0
        for row in self.stream.push(audio).rows:
            self.head.push([row])
            self.new_frames += 1
            if self.new_frames < self.hop or not self.head.ready():
                continue
            self.new_frames = 0
            self.last_score = self.head.score()
            self.hits = self.hits + 1 if self.last_score >= self.threshold else 0
            if self.hits >= self.trigger_level:
                LOG.debug(f"{self.key_phrase}: score {self.last_score:.3f}")
                self.found = True
                self.hits = 0
                self.head.clear()

    def found_wake_word(self, frame_data=None) -> bool:
        found, self.found = self.found, False
        return found

    def reset(self):
        self.found = False
        self.hits = 0
        self.new_frames = 0
        self.pending, self.pending_samples = [], 0
        self.head.clear()

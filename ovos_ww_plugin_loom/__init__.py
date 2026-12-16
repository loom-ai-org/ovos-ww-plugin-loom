import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from array import array
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

import loom
from ovos_plugin_manager.templates.hotwords import HotWordEngine

from ovos_ww_plugin_loom.families import (FAMILIES, MicroWakeWordFamily, OpenWakeWordFamily,  # noqa: F401
                                          PreciseFamily, ThresholdDecoder, TriggerDetector, per_hop)
from ovos_ww_plugin_loom.revisions import ORG


def repo_name(family, name: str) -> str:
    slug = name.lower().replace("_", "-").replace(".", "-")
    return f"{family.repo_prefix}-{slug}-loom"


def download_model(repo: str, revision: str, name: str) -> Path:
    """Download one model file of a Hugging Face repo in the export org to the cache, once."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = base / "ovos-ww-plugin-loom" / repo / revision / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{ORG}/{repo}/resolve/{revision}/{name}"
        with tempfile.TemporaryDirectory(dir=path.parent) as partial:  # two processes can download at once
            with urllib.request.urlopen(url, timeout=60) as response, open(f"{partial}/{name}", "wb") as out:
                shutil.copyfileobj(response, out)
            os.replace(f"{partial}/{name}", path)
    return path


def load_model(path, device: str, threads: int):
    """Load a model that computes on `threads` CPU threads.

    loom reads LOOM_N_THREADS when it opens a model and keeps the value for that model,
    unless the model has a recurrent sweep, after which loom reads the variable again.
    The graphs of this plugin have none. loom's default is every core. These graphs take less than a millisecond, and threads that wait for a busy
    core make them slower than real time.
    """
    previous = os.environ.get("LOOM_N_THREADS")
    os.environ["LOOM_N_THREADS"] = str(threads)
    try:
        return loom.Model.from_file(str(path), device)
    finally:
        if previous is None:
            del os.environ["LOOM_N_THREADS"]
        else:
            os.environ["LOOM_N_THREADS"] = previous


class LoomWakeWord(HotWordEngine):
    """Wake word detection with loom models of one family.

    The family class buffers the audio, scores it and decides when to trigger.
    """

    def __init__(self, key_phrase="hey mycroft", config: Optional[Dict[str, Any]] = None):
        super().__init__(key_phrase, config)
        family = self.config.get("family", "precise")
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}, expected one of {sorted(FAMILIES)}")
        family = FAMILIES[family]
        model_file = self.config.get("model_file")  # a local microWakeWord file names its own model
        name = self.config.get("model") or (Path(model_file).stem if model_file else family.default_model)
        if "/" in name:
            # mycroft.conf can carry a URL or path of another plugin, e.g. .../hey_mycroft.onnx
            name = PurePosixPath(urllib.parse.urlparse(name).path).stem
        paths = []
        for key, file_name in family.files(name):
            path = self.config.get(key)
            if not path:
                if name not in family.revisions:
                    raise ValueError(f"unknown {family.repo_prefix} model {name!r}, "
                                     f"expected one of {sorted(family.revisions)}")
                revision = self.config.get("revision", family.revisions[name])
                path = download_model(repo_name(family, name), revision, file_name)
            paths.append(path)
        device = self.config.get("device", "cpu")
        threads = int(self.config.get("threads", 1))
        models = [load_model(path, device, threads) for path in paths]
        hop_ms = int(self.config.get("hop_ms", family.default_hop_ms))
        self.family = family(name, models, self.config, hop_ms)
        self.trigger_flag = False

    def update(self, chunk: bytes):
        samples = array("h")
        samples.frombytes(chunk)
        for _, fired in self.family.feed(samples):
            if fired:
                self.trigger_flag = True

    def found_wake_word(self) -> bool:
        found, self.trigger_flag = self.trigger_flag, False
        if found:
            self.family.clear()
        return found

    def reset(self):
        self.family.reset()
        self.trigger_flag = False

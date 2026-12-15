import os
import urllib.parse
import urllib.request
from array import array
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

from ovos_plugin_manager.templates.hotwords import HotWordEngine

from ovos_ww_plugin_loom.families import (FAMILIES, MicroWakeWordFamily, OpenWakeWordFamily,  # noqa: F401
                                          PreciseFamily, ThresholdDecoder, TriggerDetector, per_hop)
from ovos_ww_plugin_loom.revisions import ORG

try:
    import loom
except ImportError:  # the tests run with a fake model
    loom = None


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
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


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
        name = self.config.get("model", family.default_model)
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
        models = [loom.Model.from_file(str(path), device) for path in paths]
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

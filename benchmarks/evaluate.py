"""Run a wake word plugin over a folder of 16 kHz mono WAV clips and write the detections of each clip.

    python benchmarks/evaluate.py CLIPS OUT.json --config '{"family": "openwakeword", "model": "alexa"}'

`--module` selects another OVOS wake word plugin, for a comparison on the same clips.
The output maps each clip path to its duration and the times of its detections, in seconds.
"""
import argparse
import json
import wave
from pathlib import Path

from ovos_plugin_manager.wakewords import load_wake_word_plugin

CHUNK = 2048  # samples per update, the default of the listener

parser = argparse.ArgumentParser()
parser.add_argument("clips", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--module", default="ovos-ww-plugin-loom")
parser.add_argument("--config", type=json.loads, default={"family": "precise"})
args = parser.parse_args()

engine = load_wake_word_plugin(args.module)("benchmark", args.config)
files = sorted(args.clips.rglob("*.wav"))
results = {}
for path in files:
    with wave.open(str(path)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16000, 1, 2), path
        pcm = clip.readframes(clip.getnframes())
    engine.reset()
    fires = []
    for start in range(0, len(pcm), 2 * CHUNK):
        engine.update(pcm[start:start + 2 * CHUNK])
        if engine.found_wake_word():
            fires.append(round((start // 2 + CHUNK) / 16000, 2))
    results[str(path.relative_to(args.clips))] = {"dur": len(pcm) / 32000, "fires": fires}
args.out.write_text(json.dumps(results))
print(f"{len(files)} clips in, {len(results)} results out, {sum(len(r['fires']) for r in results.values())} detections")

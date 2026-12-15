"""Measure the CPU load of each model family at several `hop_ms` values and write it as JSON.

    python benchmarks/cpu.py benchmarks/results/cpu-<machine>.json

The load is the CPU time of the process divided by the length of the audio: 100 % is one full core.
"""
import json
import platform
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

from ovos_ww_plugin_loom import LoomWakeWord

CHUNK_BYTES = 4096  # the default chunk of the listener
SECONDS = 60
CASES = {"precise": ("hey_mycroft", (50, 100, 200, 400)),
         "microwakeword": ("okay_nabu", (30, 60, 90, 180)),
         "openwakeword": ("alexa", (80, 160, 240))}

clips = b""
for path in sorted(Path(__file__).parent.parent.joinpath("tests/data").glob("*.wav")):
    with wave.open(str(path)) as clip:
        clips += clip.readframes(clip.getnframes())
audio = (clips * (SECONDS * 32000 // len(clips) + 1))[:SECONDS * 32000]

rows = []
for family, (model, hops) in CASES.items():
    for hop_ms in hops:
        engine = LoomWakeWord("benchmark", {"family": family, "model": model, "hop_ms": hop_ms})
        cpu, wall = time.process_time(), time.perf_counter()
        for start in range(0, len(audio), CHUNK_BYTES):
            engine.update(audio[start:start + CHUNK_BYTES])
        cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
        rows.append({"family": family, "model": model, "hop_ms": hop_ms,
                     "cpu_percent": round(100 * cpu / SECONDS, 1), "wall_percent": round(100 * wall / SECONDS, 1)})
        print(rows[-1], flush=True)
board = Path("/proc/device-tree/model")
machine = board.read_text().strip("\0 ") if board.is_file() else platform.machine()
Path(sys.argv[1]).write_text(json.dumps({"machine": machine, "arch": platform.machine(), "python": platform.python_version(),
                                         "loom-py-rt": version("loom-py-rt"), "rows": rows}, indent=1) + "\n")

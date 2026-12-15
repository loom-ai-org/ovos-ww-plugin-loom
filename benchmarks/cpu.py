"""Measure the CPU load of each model family at several `hop_ms` values and write it as JSON.

    python benchmarks/cpu.py benchmarks/results/cpu-<machine>.json

cpu_percent is the CPU time of the process divided by the length of the audio: 100 is one full core.
wall_percent is the elapsed time divided by the length of the audio: above 100 the plugin falls behind.
"""
import json
import platform
import subprocess
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

from ovos_ww_plugin_loom import LoomWakeWord

CHUNK_BYTES = 4096  # the default chunk of the listener
SECONDS = 60
BUSY_SECONDS = 5  # with waiting threads a run takes many times the audio length
MODELS = {"precise": "hey_mycroft", "microwakeword": "okay_nabu", "openwakeword": "alexa"}
# family, hop_ms, threads, another program uses one core
CASES = [(family, hop_ms, 1, False) for family, hops in (("precise", (50, 100, 200, 400)),
                                                         ("microwakeword", (30, 60, 90, 180)),
                                                         ("openwakeword", (80, 160, 240))) for hop_ms in hops]
DEFAULTS = (("precise", 200), ("microwakeword", 90), ("openwakeword", 80))
CASES += [(*default, threads, busy) for default in DEFAULTS for threads, busy in ((4, False), (1, True), (4, True))]


def measure(run, seconds, busy):
    """CPU and elapsed time of run() in percent of the audio length, with or without a program that uses one core."""
    other = subprocess.Popen([sys.executable, "-c", "while True: pass"]) if busy else None
    try:
        cpu, wall = time.process_time(), time.perf_counter()
        run()
        return {"cpu_percent": round(100 * (time.process_time() - cpu) / seconds, 1),
                "wall_percent": round(100 * (time.perf_counter() - wall) / seconds, 1)}
    finally:
        if other:
            other.kill()
            other.wait()

clips = b""
for path in sorted(Path(__file__).parent.parent.joinpath("tests/data").glob("*.wav")):
    with wave.open(str(path)) as clip:
        clips += clip.readframes(clip.getnframes())
audio = (clips * (SECONDS * 32000 // len(clips) + 1))[:SECONDS * 32000]

rows = []
for family, hop_ms, threads, busy in CASES:
    engine = LoomWakeWord("benchmark", {"family": family, "model": MODELS[family], "hop_ms": hop_ms, "threads": threads})
    seconds = BUSY_SECONDS if busy and threads > 1 else SECONDS

    def run():
        for start in range(0, seconds * 32000, CHUNK_BYTES):
            engine.update(audio[start:start + CHUNK_BYTES])

    rows.append({"family": family, "model": MODELS[family], "hop_ms": hop_ms, "threads": threads, "busy_core": busy,
                 **measure(run, seconds, busy)})
    print(rows[-1], flush=True)
board = Path("/proc/device-tree/model")
machine = board.read_text().strip("\0 ") if board.is_file() else platform.machine()
Path(sys.argv[1]).write_text(json.dumps({"machine": machine, "arch": platform.machine(), "python": platform.python_version(),
                                         "loom-py-rt": version("loom-py-rt"), "rows": rows}, indent=1) + "\n")

"""Count the detections in the output files of evaluate.py and write benchmarks/results/detection.json.

    python benchmarks/summarize.py RESULTS_DIR

RESULTS_DIR holds one pair of files for each model: loom_<family>_<model>.json from this plugin and
ref_<family>_<model>.json from the original runtime. loom_<family>_<model>@<key>=<value>.json is a run
of the same model with one setting changed. The clip folders are pos_tts/<phrase> (synthetic),
pos_real/<phrase> (recordings) and neg_* (no wake word). Only the clips in both files count.
"""
import json
import sys
from pathlib import Path

from ovos_ww_plugin_loom.families import FAMILIES

PHRASES = {"timer": "set_a_timer_for_five_minutes", "weather": "whats_the_weather"}  # else the model name


def count(clips: dict, results: list) -> dict:
    """Clips with a detection, for this plugin and for the original."""
    return {"clips": len(clips), **{side: sum(bool(result[clip]["fires"]) for clip in clips)
                                    for side, result in zip(("loom", "original"), results)}}


rows = []
for family in FAMILIES:
    for path in sorted(Path(sys.argv[1]).glob(f"loom_{family}_*.json")):
        model, _, setting = path.stem.removeprefix(f"loom_{family}_").partition("@")
        results = [json.loads(p.read_text()) for p in (path, path.with_name(f"ref_{family}_{model}.json"))]
        shared = {clip: r["dur"] for clip, r in results[0].items() if clip in results[1]}
        phrase = PHRASES.get(model, model.removesuffix("_v1"))
        tts, real = ({c: d for c, d in shared.items() if c.startswith(f"{kind}/{phrase}/")}
                     for kind in ("pos_tts", "pos_real"))
        negative = {c: d for c, d in shared.items() if c.startswith("neg_")}
        rows.append({"family": family, "model": model, "setting": setting, "synthetic": count(tts, results),
                     "recordings": count(real, results) if real else None,
                     "negative": {"minutes": round(sum(negative.values()) / 60, 1),
                                  **{side: sum(len(result[c]["fires"]) for c in negative)
                                     for side, result in zip(("loom", "original"), results)}}})
out = Path(__file__).parent / "results/detection.json"
out.write_text(json.dumps({"chunk_samples": {"precise": 2048, "microwakeword": 1280, "openwakeword": 1280},
                           "rows": rows}, indent=1) + "\n")
print(f"{len(rows)} rows written to {out}")

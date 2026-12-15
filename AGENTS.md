# ovos-ww-plugin-loom

An OpenVoiceOS wake word plugin for Precise, microWakeWord and openWakeWord models on the loom runtime.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_ww_plugin_loom/__init__.py` | the plugin class `LoomWakeWord`, the download and the model load |
| `ovos_ww_plugin_loom/families.py` | one class for each family: buffers, graph calls and trigger |
| `ovos_ww_plugin_loom/revisions.py` | the models and their pinned Hugging Face commits |
| `benchmarks/` | detection and CPU measurements, with the results in `benchmarks/results/` |
| `docs/` | the documentation; start at `docs/index.md` |

## Commands

```bash
uv venv && uv pip install --prerelease=allow -e ".[test]"
uv run --no-project pytest tests
LOOM_WW_REAL=1 uv run --no-project pytest tests/test_real.py   # downloads real models
```

## Rules

- The only runtime dependencies are `ovos-plugin-manager` and `loom-py-rt`. The code must run on a Raspberry Pi Zero without numpy.
- `update` takes chunks of any size, and the chunk size never changes a score.
- Pin each model to a commit in `revisions.py`, never to a branch.
- Load models with `load_model`, which limits the CPU threads of this plugin and of no other.
- Do not test detection with espeak audio. Use recordings or a neural voice.
- Never type a measured number into the docs. Change the result file, then run the scripts in `docs/img/`.
- Never edit `version.py`.

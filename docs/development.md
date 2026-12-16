# Development
<!-- agent-hint
covers: how to run the tests and the benchmarks, and how to add a model or a family
source: tests/, benchmarks/, ovos_ww_plugin_loom/families.py:FAMILIES, ovos_ww_plugin_loom/revisions.py
generated: no
verify: pytest -q tests/test_docs.py
see: index.md
-->

This page is for a person who changes the plugin.

## Tests

```bash
uv venv
uv pip install --prerelease=allow -e ".[test]"
uv run --no-project pytest tests
```

- `tests/test_unit.py` uses fake models. It checks the audio slices, the size of each graph input and the trigger rules.
- `tests/test_docs.py` compares the documentation with the code and the result files.
- `tests/test_real.py` downloads real models, and runs only when `LOOM_WW_REAL=1`. It streams a clip through the plugin, and compares each score with a direct call of the same GGUF files. The largest permitted difference is 1e-4.

```bash
LOOM_WW_REAL=1 uv run --no-project pytest tests/test_real.py
```

The clips in `tests/data` come from the Piper voice `en_US-libritts_r-medium`, with added noise.

## Benchmarks

`benchmarks/cpu.py` measures the CPU load of each family:

```bash
python benchmarks/cpu.py benchmarks/results/cpu.json
```

`benchmarks/evaluate.py` runs a wake word plugin over a folder of clips, and writes the detections of each clip. `--module` selects another plugin, for a comparison on the same clips:

```bash
python benchmarks/evaluate.py clips loom_precise_hey_mycroft.json --config '{"family": "precise", "model": "hey_mycroft"}'
python benchmarks/evaluate.py clips ref_precise_hey_mycroft.json --module ovos-ww-plugin-precise-onnx --config '{"sensitivity": 0.5}'
```

`evaluate.py` makes the Precise results of both runtimes, with chunks of 2048 samples. The microWakeWord and openWakeWord results come from scripts outside this repository: the plugin with chunks of 1280 samples, and the original runtimes, TFLite and onnxruntime, on the same clips. `chunk_samples` in the result file records the chunk of each family.

`benchmarks/summarize.py` counts the detections of a folder of these files, and writes `benchmarks/results/detection.json`. The clips are not in the repository, because they come from datasets with their own terms.

## Figures and tables

After a change of a result file, make the figures and the tables again:

```bash
uv run --no-project --with matplotlib python docs/img/plot_detection.py
uv run --no-project --with matplotlib python docs/img/plot_cpu.py
```

`tests/test_docs.py` fails when a table or the data of a figure does not agree with its result file.

## Add a model

1. Export the model to GGUF and publish it as `<family>-<model>-loom`.
2. Add the name and the commit to the table of the family in `ovos_ww_plugin_loom/revisions.py`. A microWakeWord model also needs its step, cutoff and sliding window.
3. Make the tables again, as in [Figures and tables](#figures-and-tables).

## Add a family

1. Write a class in `ovos_ww_plugin_loom/families.py`:

   | Member | Purpose |
   | :--- | :--- |
   | `repo_prefix`, `default_model`, `default_hop_ms`, `revisions` | class attributes |
   | `files(name)` | the pairs of setting key and file name |
   | `__init__(name, models, config, hop_ms)` | keeps the loaded models, in the order of `files` |
   | `feed(samples)` | takes 16-bit samples, and returns one `(score, fired)` pair for each hop |
   | `clear()` | empties the buffers |
   | `reset()` | empties the buffers and the trigger |

2. Add the class to `FAMILIES`.
3. Add its settings to [Configuration](configuration.md).

---
[← How it works](how-it-works.md) · [Home](index.md)

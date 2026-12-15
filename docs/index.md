# ovos-ww-plugin-loom documentation
<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: diff <(ls docs/*.md | grep -v index.md | xargs -n1 basename | sort) <(grep -o '([a-z0-9-]*\.md)' docs/index.md | tr -d '()' | sort -u)
see: ../README.md
-->

Wake word detection for OpenVoiceOS with 24 models of three families, on one small runtime.

<!-- detection-figure:start -->
![Clips with a detection. Synthetic speech: from timer (openWakeWord) 100 % to okay_nabu (microWakeWord) 48 %. Real recordings: alexa (openWakeWord) 96 %, hey_mycroft (openWakeWord) 42 %, hey_mycroft (microWakeWord) 59 %, hey_mycroft (Precise) 47 %, alexa (microWakeWord) 97 %, alexa_v1 (microWakeWord) 92 %.](img/detection.png)
<!-- detection-figure:end -->

`img/plot_detection.py` makes this figure from `benchmarks/results/detection.json`. [Models](models.md#detection-rates) explains the test.

## Quickstart

```bash
uv pip install --prerelease=allow ovos-ww-plugin-loom
```

```json
{
  "hotwords": {
    "hey_mycroft": {"module": "ovos-ww-plugin-loom"}
  }
}
```

```text
Loading hotword: hey_mycroft with engine: <ovos_ww_plugin_loom.LoomWakeWord object at 0x7f...>
```

## Pages

| Page | What you get there |
| :--- | :--- |
| [Getting started](getting-started.md) | Install, configuration, a test on a WAV file, and fixes for a plugin that does not load |
| [Models](models.md) | Each model, its detection rate and its licence |
| [Configuration](configuration.md) | Each setting, and the use of local model files |
| [Tuning](tuning.md) | Fewer missed or false detections, and less CPU |
| [How it works](how-it-works.md) | The path from audio to a detection, for each family |
| [Development](development.md) | Tests, benchmarks, and how to add a model or a family |

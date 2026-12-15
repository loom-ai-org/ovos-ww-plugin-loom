# ovos-ww-plugin-loom
<!-- agent-hint
covers: what the plugin does, install, the smallest config, and where each topic is documented
source: ovos_ww_plugin_loom/__init__.py, pyproject.toml
generated: no
verify: pytest -q tests/test_docs.py
see: docs/index.md
-->

An OpenVoiceOS wake word plugin. It runs Mycroft Precise, microWakeWord and openWakeWord models on the [loom](https://github.com/loom-ai-org/loom-py) runtime. One plugin replaces three runtimes, and it needs no numpy, onnxruntime or TFLite.

## Install

```bash
uv pip install --prerelease=allow ovos-ww-plugin-loom
```

PyPI has `loom-py-rt` wheels for Python 3.10 to 3.13 on Linux (x86-64, 64-bit ARM) and macOS. For a Raspberry Pi Zero, see [armv6l](docs/getting-started.md#raspberry-pi-zero-armv6l).

## Quickstart

Put this in `~/.config/mycroft/mycroft.conf` and restart the listener. `hotwords` is a top-level key, not a part of `listener`.

```json
{
  "listener": {
    "wake_word": "hey_mycroft"
  },
  "hotwords": {
    "hey_mycroft": {
      "module": "ovos-ww-plugin-loom"
    }
  }
}
```

The log of the listener shows the plugin, with no `Failed to load hotword` line after it:

```text
Loading hotword: hey_mycroft with engine: <ovos_ww_plugin_loom.LoomWakeWord object at 0x7f...>
```

## Choose a model

| Family | Wake words | Use it when |
| :--- | :--- | :--- |
| `precise` (default) | hey mycroft, marvin, sheila and 3 more | the CPU is small, for example a Raspberry Pi Zero |
| `openwakeword` | alexa, hey jarvis, hey mycroft, hey rhasspy, timer, weather | you want one of these words and the licence permits your use |
| `microwakeword` | okay nabu, hey jarvis, alexa, hey home assistant and 4 more | you want a word that the other families do not have |

[Models](docs/models.md) has the full list, the measured detection rates and the licences.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Getting started](docs/getting-started.md) | Install, configuration, a test on a WAV file, and fixes for a plugin that does not load |
| [Models](docs/models.md) | Each model, its detection rate and its licence |
| [Configuration](docs/configuration.md) | Each setting, and the use of local model files |
| [Tuning](docs/tuning.md) | Fewer missed or false detections, and less CPU |
| [How it works](docs/how-it-works.md) | The path from audio to a detection, for each family |
| [Development](docs/development.md) | Tests, benchmarks, and how to add a model or a family |

## Licence

The plugin is Apache-2.0. Each model has its own licence: see [Models](docs/models.md#licences).

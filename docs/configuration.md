# Configuration
<!-- agent-hint
covers: each setting of the plugin, its default and its effect, and how to use local model files
source: ovos_ww_plugin_loom/__init__.py:LoomWakeWord, ovos_ww_plugin_loom/families.py
generated: no
verify: pytest -q tests/test_docs.py
see: tuning.md
-->

This page lists each setting. All of them go in the entry of the wake word under `hotwords`.

## Example

```json
{
  "hotwords": {
    "okay_nabu": {
      "module": "ovos-ww-plugin-loom",
      "family": "microwakeword",
      "model": "okay_nabu",
      "threshold": 0.9,
      "listen": true,
      "active": true
    }
  }
}
```

`listen` and `active` are settings of the listener. The listener needs them for a second wake word. The wake word in `listener.wake_word` works without them.

## Settings for all families

| Key | Default | Effect |
| :--- | :--- | :--- |
| `family` | `"precise"` | `precise`, `microwakeword` or `openwakeword`. |
| `model` | `hey_mycroft`, or `okay_nabu` for microWakeWord | The model name. See [Models](models.md). |
| `hop_ms` | `200` (Precise), `90` (microWakeWord), `80` (openWakeWord) | Audio between two scores. A larger value uses less CPU. See [Tuning](tuning.md#use-less-cpu). |
| `threads` | `1` | CPU threads for each model. |
| `device` | `"cpu"` | The loom device. |
| `revision` | the pinned revision | The Hugging Face revision to download. |

`model` can also be a URL or a path, such as the `.onnx` URL in the default `hey_mycroft` configuration of OpenVoiceOS. The plugin then uses only the file name without its extension, here `hey_mycroft`. It does not load that file. To load your own file, see [local model files](#local-model-files).

## Settings for one family

| Key | Family | Default | Effect |
| :--- | :--- | :--- | :--- |
| `sensitivity` | `precise` | `0.5` | A score above `1 - sensitivity` is active. A higher value detects more. |
| `trigger_level` | `precise` | `3` | The trigger needs `trigger_level + 1` active steps of 50 ms. At the default `hop_ms`, only a value of `10` or more has an effect. See [Tuning](tuning.md#hop_ms-and-the-trigger). |
| `threshold` | `microwakeword` | the value of the model, `0.5` to `0.97` | The lowest average score that is a detection. A lower value detects more. |
| `threshold` | `openwakeword` | `0.5` | The lowest score that is a detection. A lower value detects more. |
| `step_ms` | `microwakeword` | the value of the model, `20` or `30` | The audio of one model step. |
| `sliding_window` | `microwakeword` | the value of the model, `5` or `10` | The number of steps in the average. |

## Local model files

A path in one of these keys replaces the download of that file. The plugin downloads the files that have no path.

| Key | Family | File |
| :--- | :--- | :--- |
| `frame_model` | `precise` | `precise_frame.gguf` |
| `classifier_model` | `precise` | `<model>_classifier.gguf` |
| `model_file` | `microwakeword` | `<model>.gguf` |
| `melspectrogram_model` | `openwakeword` | `oww_melspectrogram_1760.gguf` |
| `embedding_model` | `openwakeword` | `oww_embedding_76x32.gguf` |
| `classifier_model` | `openwakeword` | `<model>.gguf` |
| `verifier_model` | `openwakeword` | `hey_jarvis_verifier.gguf`, for `hey_jarvis` only |

A device without a network needs all the files of its family. This is a Precise model from local files:

```json
{
  "hotwords": {
    "hey_mycroft": {
      "module": "ovos-ww-plugin-loom",
      "frame_model": "/opt/ww/precise_frame.gguf",
      "classifier_model": "/opt/ww/hey_mycroft_classifier.gguf"
    }
  }
}
```

A microWakeWord model that is not in the [model list](models.md) also needs its parameters. They are in the JSON manifest of the original model: `probability_cutoff` is `threshold`, and `sliding_window_size` (version 2) or `sliding_window_average_size` (version 1) is `sliding_window`. `step_ms` is `30` for a version 2 model and `20` for a version 1 model.

```json
{
  "hotwords": {
    "my_word": {
      "module": "ovos-ww-plugin-loom",
      "family": "microwakeword",
      "model_file": "/opt/ww/my_word.gguf",
      "step_ms": 30,
      "sliding_window": 5,
      "threshold": 0.95
    }
  }
}
```

## Cache

The plugin downloads each file once, to `$XDG_CACHE_HOME/ovos-ww-plugin-loom/<repository>/<revision>/`. `XDG_CACHE_HOME` is `~/.cache` by default. To prepare a device for use without a network, copy this folder from another machine.

---
[← Models](models.md) · [Home](index.md) · [Tuning →](tuning.md)

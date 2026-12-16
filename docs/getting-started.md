# Getting started
<!-- agent-hint
covers: install, enable the plugin in OpenVoiceOS, test a model on a WAV file, and fix a plugin that does not load
source: ovos_ww_plugin_loom/__init__.py, tests/data/
generated: no
verify: pytest -q tests/test_docs.py
see: models.md
-->

This page takes you from the install to a wake word that the listener detects.

## Install

Install the plugin in the environment of the listener:

```bash
uv pip install --prerelease=allow ovos-ww-plugin-loom
```

PyPI has wheels of the `loom-py-rt` runtime for Python 3.10 to 3.13 on Linux (x86-64, 64-bit ARM) and macOS.

### Raspberry Pi Zero (armv6l)

PyPI has no `loom-py-rt` wheel for the Raspberry Pi Zero, Zero W and Pi 1. The loom-py release page has one, for Python 3.11 only. Install it before the plugin:

```bash
uv pip install https://github.com/loom-ai-org/loom-py/releases/download/1.0.0/loom_py_rt-1.0.0-cp311-cp311-linux_armv6l.whl
uv pip install --prerelease=allow ovos-ww-plugin-loom
```

## Enable the plugin

1. Open `~/.config/mycroft/mycroft.conf`.
2. Add the wake word to `hotwords`. This key is at the top level of the file. The listener ignores it inside `listener`.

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

3. Restart the listener. On its first start the plugin downloads the model, so the device needs a network connection.
4. Look for this line in the log of the listener. No `Failed to load hotword` line must come after it.

   ```text
   Loading hotword: hey_mycroft with engine: <ovos_ww_plugin_loom.LoomWakeWord object at 0x7f...>
   ```

## Use another wake word

The name under `hotwords` and the value of `wake_word` must be the same. `family` and `model` select the model. This example uses the openWakeWord model for "hey jarvis":

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-loom",
      "family": "openwakeword",
      "model": "hey_jarvis"
    }
  }
}
```

[Models](models.md) lists each family and model.

## Test a model on a WAV file

The plugin also works without the listener. Save this as `detect.py`. The file must have a sample rate of 16 kHz, one channel and 16-bit samples.

```python
import sys
import wave

from ovos_ww_plugin_loom import LoomWakeWord

engine = LoomWakeWord("hey mycroft", {"family": "precise", "model": "hey_mycroft"})
with wave.open(sys.argv[1]) as clip:  # 16 kHz, mono, 16 bits
    for i in range(0, clip.getnframes(), 2048):
        engine.update(clip.readframes(2048))
        if engine.found_wake_word():
            print(f"wake word at {(i + 2048) / 16000:.2f} s")
```

Run it on a clip from this repository:

```bash
python detect.py tests/data/hey_mycroft.wav
```

```text
wake word at 2.05 s
```

## When the plugin does not load

The log shows `Failed to load hotword`, and the reason follows. The default `hey_mycroft` configuration has a `fallback_ww`, so the listener can continue with another plugin. The line `Loaded the Wake Word ... with module ovos-ww-plugin-loom` comes before the plugin starts, so it does not show that the plugin works. Look for the `Loading hotword` line of step 4.

| Message | Cause and fix |
| :--- | :--- |
| `unknown precise model '...'` | The model is not in the family. The message lists the names that are. |
| `the microWakeWord file '...' needs the settings ...` | A local file has no known parameters. See [local files](configuration.md#local-model-files). |
| `URLError` or `HTTPError` | The download failed. Connect the device for the first start, or use [local files](configuration.md#local-model-files). |
| `Wake Word hey_mycroft with module ovos-ww-plugin-loom failed to load` | The runtime `loom-py-rt` is not installed. On armv6l, use [its wheel](#raspberry-pi-zero-armv6l). |

---
[Home](index.md) · [Models →](models.md)

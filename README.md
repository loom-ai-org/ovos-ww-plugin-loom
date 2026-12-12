# ovos-ww-plugin-loom

An OpenVoiceOS wake word plugin. It runs wake word models on the [loom](https://github.com/loom-ai-org/loom-py) runtime. The first supported family is Mycroft Precise-lite.

## Install

```bash
uv pip install ovos-ww-plugin-loom
```

On a Raspberry Pi Zero, Zero W or Pi 1 (armv6l), PyPI has no `loom-py-rt` wheel. Install the wheel from the loom-py release page first.

## Configure

```json
"listener": {
  "wake_word": "hey_mycroft",
  "hotwords": {
    "hey_mycroft": {
      "module": "ovos-ww-plugin-loom",
      "model": "/path/to/hey_mycroft.gguf",
      "sensitivity": 0.5
    }
  }
}
```

See [docs/index.md](docs/index.md) for all settings.

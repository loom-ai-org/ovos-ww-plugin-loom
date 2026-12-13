# ovos-ww-plugin-loom

## Contents

- [Function](#function)
- [Settings](#settings)
- [Trigger timing](#trigger-timing)
- [Model](#model)
- [Tests](#tests)

## Function

The plugin gives the OpenVoiceOS listener a wake word engine. It runs a loom model (`.gguf` file).

The plugin keeps the last 1.5 s of audio in a ring buffer. For each chunk it does these steps:

1. It adds the 16-bit mono PCM chunk to the ring. The ring holds 24000 samples at 16 kHz. Missing history counts as silence.
2. It counts the new samples. Until `hop_ms` of new audio has arrived, it does nothing more.
3. It scores the ring. The model returns one raw probability.
4. The threshold decoder maps the raw probability to a near-linear score.
5. The trigger detector uses the score. It sets the found flag when the wake word is present.

`found_wake_word()` returns the flag and clears it. It also clears the ring, so the same audio cannot trigger twice. `reset()` clears the ring, the flag and the trigger state.

The plugin loads the model once and runs one inference on silence. This warm-up moves the first-call cost out of the listening loop.

## Settings

| Key | Default | Function |
| :--- | :--- | :--- |
| `frame_model` | the family default | Path to the frame `.gguf` file: 1600 samples in, 13 MFCC values out. Without it, the plugin downloads the default file once, from a pinned Hugging Face revision, to `~/.cache/ovos-ww-plugin-loom/`. The Precise default is `OpenVoiceOS/precise-hey-mycroft-loom`. |
| `classifier_model` | the family default | Path to the classifier `.gguf` file: the last 29 frames in, the wake score out. The download works as for `frame_model`. |
| `family` | `"precise"` | Model family. `precise` is the only family. |
| `hop_ms` | `200` | Audio that must arrive between two scores, rounded to a multiple of 50 ms. Each 50 ms of audio costs one frame call, about 9 ms on a Pi Zero W. One score costs about 6 ms. |
| `device` | `"cpu"` | Device that loom uses. |
| `sensitivity` | `0.5` | A score above `1 - sensitivity` counts as active. |
| `trigger_level` | `3` | Active updates needed, counted at 50 ms steps. See below. |

## Trigger timing

The Precise trigger detector counts updates. In the original plugin, one update takes 50 ms. The plugin converts the counts to `hop_ms` updates, so the timing per second stays the same:

```
updates_needed = max(2, round((trigger_level + 1) * 50 / hop_ms))
lockout        = max(1, round(8 * 50 / hop_ms))
```

The detector fires when the count of active updates exceeds `updates_needed - 1`. After a trigger it ignores the next `lockout` updates. With `hop_ms` at 50, the counts equal the original values (4 active updates, lockout 8). With the default `hop_ms` of 200, two active updates fire the trigger, and the lockout is 2 updates (400 ms). The minimum of 2 makes sure that one false score cannot fire the trigger.

## Model

The Precise family needs a model with these properties:

- Input: exactly 24000 samples (1.5 s at 16 kHz) as floats from -1 to 1.
- Output: raw sigmoid probabilities with the labels `not-wake` and `wake`.
- The MFCC frontend is part of the model file.

The plugin calls `model.speech2class.infer(samples).probability("wake")`.

A new family is a class with `window_samples`, `score(model, samples)` and `reset()`. Add it to `FAMILIES` in `ovos_ww_plugin_loom/__init__.py`.

## Tests

```bash
uv pip install -e ".[test]"
pytest tests
```

The unit tests use a fake model. The test in `tests/test_model.py` runs a real model on silence. It runs only when `loom-py-rt` is installed and `LOOM_PRECISE_GGUF` holds the path to a Precise `.gguf` file.

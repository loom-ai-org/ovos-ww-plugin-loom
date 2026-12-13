# ovos-ww-plugin-loom

## Contents

- [Function](#function)
- [Settings](#settings)
- [Models](#models)
- [Precise](#precise)
- [microWakeWord](#microwakeword)
- [openWakeWord](#openwakeword)
- [Tests](#tests)

## Function

The plugin gives the OpenVoiceOS listener a wake word engine. It runs loom models (`.gguf` files) of one family: Precise, microWakeWord or openWakeWord.

`update(chunk)` takes 16-bit mono PCM at 16 kHz in chunks of any size. The family class buffers the audio, scores it every hop and decides when the wake word is present. The plugin then sets the found flag.

`found_wake_word()` returns the flag and clears it. It also clears the audio and feature buffers of the family, so the same audio cannot trigger twice. `reset()` clears the buffers, the flag and the trigger state.

The plugin loads the models once and runs one inference on silence. This warm-up moves the first-call cost out of the listening loop. The buffers start with the state of silence, so the first score does not wait for the buffers to fill.

## Settings

| Key | Default | Function |
| :--- | :--- | :--- |
| `family` | `"precise"` | `precise`, `microwakeword` or `openwakeword`. |
| `model` | `hey_mycroft` for Precise and openWakeWord, `okay_nabu` for microWakeWord | Model name. See [Models](#models). |
| `revision` | the pinned revision of the model | Hugging Face revision to download. |
| `hop_ms` | `200` (Precise), `90` (microWakeWord), `80` (openWakeWord) | Audio that must arrive between two scores. The family rounds it to whole frames, steps or chunks. |
| `device` | `"cpu"` | Device that loom uses. |
| `sensitivity` | `0.5` | Precise only. A score above `1 - sensitivity` counts as active. |
| `trigger_level` | `3` | Precise only. Active updates needed, counted at 50 ms steps. |
| `threshold` | the cutoff of the model (microWakeWord), `0.5` (openWakeWord) | The trigger score. A score at or above it counts. |
| `frame_model`, `classifier_model` | download | Precise: paths to the files. |
| `model_file` | download | microWakeWord: path to the file. |
| `melspectrogram_model`, `embedding_model`, `classifier_model`, `verifier_model` | download | openWakeWord: paths to the files. `verifier_model` applies to `hey_jarvis` only. |

A path in the settings replaces the download of that file. The other files still come from the download.

## Models

The Hugging Face organisation `OpenVoiceOS-Model-Exports` holds one repository for each model, named `<family>-<slug>-loom`. The slug is the model name in lower case, with `_` and `.` replaced by `-`. For example, the model `okay_nabu_v1` of microWakeWord is in `microwakeword-okay-nabu-v1-loom`.

The plugin downloads each file once, from a pinned revision (`revisions.py`), to `~/.cache/ovos-ww-plugin-loom/<repo>/<revision>/<file>`.

| Family | Models |
| :--- | :--- |
| Precise | `android`, `athena-en-0.3.0-20190801-eltocino`, `christopher`, `computer`, `cough_cv`, `eyordenador-es-0.2.0-20190815-eltocino`, `eyordenador-es-0.3.0-20190815-eltocino`, `hey_chatterbox`, `hey_firefox`, `hey_k9`, `hey_kit`, `hey_moxie`, `hey_mycroft`, `hey_mycroft_mk1`, `hey_robin`, `hey_scout`, `jarvis`, `marvin`, `o_sauro`, `sheila` |
| microWakeWord | `alexa`, `alexa_v1`, `choo_choo_homie`, `hey_home_assistant`, `hey_jarvis`, `hey_jarvis_v1`, `hey_mycroft`, `hey_peppa_pig`, `okay_computer`, `okay_nabu`, `okay_nabu_v1` |
| openWakeWord | `alexa`, `hey_jarvis`, `hey_mycroft`, `hey_rhasspy`, `timer`, `weather` |

The microWakeWord model `vad` is a voice activity detector, not a wake word. The plugin raises an error for it.

Each family is a class in `ovos_ww_plugin_loom/families.py` with `files(name)`, `feed(samples)`, `clear()` and `reset()`. `feed` takes 16-bit samples and returns one `(score, fired)` pair for each scored hop. Add a new family to `FAMILIES`.

## Precise

A Precise model has two graphs. The frame graph (`precise_frame.gguf`) maps 1600 samples to 13 MFCC values. The classifier (`<name>_classifier.gguf`) maps the last 29 frames (377 values) to `[not-wake, wake]`. The plugin makes one frame for each 800 new samples (50 ms), so a score does not cost a full window.

A threshold decoder maps the wake probability to a near-linear score. A trigger detector counts the active scores. In the original plugin, one update takes 50 ms. The plugin converts the counts to `hop_ms` updates, so the timing per second stays the same:

```
updates_needed = max(2, round((trigger_level + 1) * 50 / hop_ms))
lockout        = max(1, round(8 * 50 / hop_ms))
```

The detector fires when the count of active updates exceeds `updates_needed - 1`. After a trigger it ignores the next `lockout` updates. With `hop_ms` at 50, the counts equal the original values (4 active updates, lockout 8). With `hop_ms` at 200, two active updates fire the trigger, and the lockout is 2 updates. The minimum of 2 makes sure that one false score cannot fire the trigger.

## microWakeWord

A microWakeWord model (`<name>.gguf`) has one graph. It maps a fixed window of float samples from -1 to 1 to `[not-wake, wake]`. The plugin reads the window length from the model: 12160 to 32800 samples, depending on the model.

The original runs the model every step: 30 ms for the v2 models and 20 ms for the v1 models. It averages the last `sliding_window_size` scores (5 for v2, 10 for v1) and fires when the average is at least `probability_cutoff`.

The plugin scores the last window every `hop_ms`, rounded to whole steps. It averages the last `round(sliding_window_size / steps_per_hop)` scores, at least 1. This is the same time span as in the original. With `hop_ms` at 90, a v2 model scores every 3 steps and averages 2 scores. It fires when it has a full average that is at least the cutoff. After a trigger, the average starts again, so a new trigger needs a full set of new scores.

The cutoff and the window of each model are in `revisions.py`. The `threshold` setting replaces the cutoff.

## openWakeWord

An openWakeWord model uses three graphs and works on 1280 new samples (80 ms) at a time:

1. The mel graph (`oww_melspectrogram_1760.gguf`) takes 1760 samples as floats in the 16-bit range: the 1280 new samples and the 480 before them. It returns 8 frames of 32 values. The plugin calls it once for each chunk, because the graph scales its output for each call.
2. The embedding graph (`oww_embedding_76x32.gguf`) takes the last 76 mel frames and returns 96 values. The plugin calls it once for each chunk.
3. The classifier (`<name>.gguf`) takes the last T embeddings. T comes from the input size of the classifier: 16 for most models, 22 for `weather` and 34 for `timer`. It returns class probabilities.

The wake score is `p(wake)`. The `timer` model has 7 classes and the class `none` first, so its wake score is `1 - p(none)`. The `hey_jarvis` model has a verifier (`hey_jarvis_verifier.gguf`). When the primary score is 0.5 or more, the verifier scores the same input and its score replaces the primary score.

The plugin fires when the score is at least `threshold`. `hop_ms` sets how many chunks pass between two scores. The mel and embedding graphs run for every chunk.

## Tests

```bash
uv pip install -e ".[test]"
pytest tests
```

The unit tests use fake models. They check the sample slices, the element counts and the number of calls of each family.

The tests in `tests/test_real.py` run real models, downloaded with the plugin. They run when `loom-py-rt` is installed and `LOOM_WW_REAL=1`:

```bash
LOOM_WW_REAL=1 pytest tests/test_real.py
```

They compare the streamed scores of Precise `hey_mycroft`, microWakeWord `okay_nabu` and `okay_nabu_v1`, and openWakeWord `hey_jarvis`, `alexa`, `timer` and `weather` with scores from the GGUF files that the test calls directly. The maximum difference is 1e-4.

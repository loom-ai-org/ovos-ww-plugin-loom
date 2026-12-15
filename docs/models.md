# Models
<!-- agent-hint
covers: which wake word models exist, how often each one detects its phrase, and their licences
source: ovos_ww_plugin_loom/revisions.py, benchmarks/results/detection.json
generated: the two tables, by docs/img/plot_detection.py
verify: pytest -q tests/test_docs.py
see: configuration.md
-->

This page helps you choose a model. Set its family and name in the [configuration](configuration.md).

<!-- models:start -->
| Family | Models |
| :--- | :--- |
| `precise` | `android`, `cough_cv`, `hey_mycroft`, `hey_mycroft_mk1`, `hey_robin`, `marvin`, `sheila` |
| `microwakeword` | `alexa`, `alexa_v1`, `choo_choo_homie`, `hey_home_assistant`, `hey_jarvis`, `hey_jarvis_v1`, `hey_mycroft`, `hey_peppa_pig`, `okay_computer`, `okay_nabu`, `okay_nabu_v1` |
| `openwakeword` | `alexa`, `hey_jarvis`, `hey_mycroft`, `hey_rhasspy`, `timer`, `weather` |
<!-- models:end -->

The names that end in `_v1` are the first generation of microWakeWord models. The microWakeWord model `vad` detects speech, not a wake word, so the plugin refuses it.

## Detection rates

<!-- detection-figure:start -->
![Clips with a detection. Synthetic speech: from timer (openWakeWord) 100 % to okay_nabu (microWakeWord) 48 %. Real recordings: alexa (openWakeWord) 96 %, hey_mycroft (openWakeWord) 42 %, hey_mycroft (microWakeWord) 59 %, hey_mycroft (Precise) 47 %, alexa (microWakeWord) 97 %, alexa_v1 (microWakeWord) 92 %.](img/detection.png)
<!-- detection-figure:end -->

`img/plot_detection.py` makes this figure and the table from `benchmarks/results/detection.json`. Each cell gives the clips with a detection and the number of clips. "Original" is the runtime that each family comes from, on the same clips: `ovos-ww-plugin-precise-onnx` for Precise, onnxruntime for openWakeWord, and TFLite for microWakeWord.

<!-- detection:start -->
| Family | Model | Synthetic, loom | Synthetic, original | Recordings, loom | Recordings, original | False, loom | False, original | Minutes without the word |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `precise` | `hey_mycroft` | 39/60 | 32/60 | 140/300 | 135/300 | 6 | 2 | 29.5 |
| `precise` | `hey_mycroft`, `trigger_level=10` | 28/60 | 32/60 | 131/300 | 135/300 | 1 | 2 | 29.5 |
| `microwakeword` | `alexa` | 36/60 | 35/60 | 101/104 | 102/104 | 0 | 1 | 29.5 |
| `microwakeword` | `alexa_v1` | 34/60 | 34/60 | 96/104 | 95/104 | 1 | 0 | 29.5 |
| `microwakeword` | `choo_choo_homie` | 57/60 | 57/60 | no clips | no clips | 4 | 4 | 29.5 |
| `microwakeword` | `hey_home_assistant` | 55/60 | 56/60 | no clips | no clips | 0 | 0 | 29.5 |
| `microwakeword` | `hey_jarvis` | 55/60 | 55/60 | no clips | no clips | 1 | 0 | 29.5 |
| `microwakeword` | `hey_jarvis_v1` | 59/60 | 58/60 | no clips | no clips | 2 | 2 | 29.5 |
| `microwakeword` | `hey_mycroft` | 50/60 | 54/60 | 176/300 | 176/300 | 3 | 3 | 29.5 |
| `microwakeword` | `hey_peppa_pig` | 48/60 | 49/60 | no clips | no clips | 3 | 0 | 29.5 |
| `microwakeword` | `okay_computer` | 42/60 | 42/60 | no clips | no clips | 0 | 0 | 29.5 |
| `microwakeword` | `okay_nabu` | 29/60 | 32/60 | no clips | no clips | 0 | 0 | 29.5 |
| `microwakeword` | `okay_nabu_v1` | 50/60 | 51/60 | no clips | no clips | 0 | 0 | 29.5 |
| `openwakeword` | `alexa` | 57/60 | 57/60 | 100/104 | 100/104 | 2 | 2 | 29.5 |
| `openwakeword` | `hey_jarvis` | 57/60 | 57/60 | no clips | no clips | 0 | 0 | 29.5 |
| `openwakeword` | `hey_mycroft` | 50/60 | 50/60 | 127/300 | 127/300 | 0 | 0 | 29.5 |
| `openwakeword` | `hey_rhasspy` | 36/60 | 36/60 | no clips | no clips | 0 | 0 | 29.5 |
| `openwakeword` | `timer` | 60/60 | 60/60 | no clips | no clips | 2 | 2 | 29.5 |
| `openwakeword` | `weather` | 59/60 | 59/60 | no clips | no clips | 1 | 1 | 29.5 |
<!-- detection:end -->

How to read the numbers:

- **Synthetic clips:** 60 clips for each phrase, from 20 English Piper voices at 3 speeds. The clips have added noise, and 60 % of them also have room echo.
- **Real recordings:** 104 clips of "alexa" from the Picovoice wake word benchmark, and 300 clips of "hey mycroft" that Mycroft users recorded. Many of the "hey mycroft" clips are old and noisy. The other phrases have no real recordings in this test.
- **False detections:** the count on clips without the wake word: read English speech, single words, noise, and recordings of other wake words ("smart mirror", "snowboy" and "view glass"). The minutes are too few to give a rate for each day. Use them to find a model that is clearly worse than the others.
- The second row of Precise `hey_mycroft` has `trigger_level` at `10`. Its results are near those of the original plugin. See [Tuning](tuning.md#the-plugin-detects-words-that-nobody-said).
- The models without a row have no test clips.

A model that detects less here can do well with your voice and microphone. Test two models before you decide.

## Licences

| Family | Licence of the models |
| :--- | :--- |
| `openwakeword` | CC BY-NC-SA 4.0: no commercial use |
| `microwakeword` | Apache-2.0 |
| `precise` | The source repository, `OpenVoiceOS/precise-lite-models`, has no licence file |

## Where the models come from

Each model has its own repository in the Hugging Face organisation [OpenVoiceOS-Model-Exports](https://huggingface.co/OpenVoiceOS-Model-Exports), with the name `<family>-<model>-loom`. The model part is in lower case, with `-` in place of `_` and `.`. For example, `okay_nabu_v1` of microWakeWord is in `microwakeword-okay-nabu-v1-loom`.

`ovos_ww_plugin_loom/revisions.py` pins the revision of each repository, so an update of a repository does not change an installed plugin.

---
[← Getting started](getting-started.md) · [Home](index.md) · [Configuration →](configuration.md)

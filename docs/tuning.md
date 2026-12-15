# Tuning
<!-- agent-hint
covers: what to change when the plugin misses the wake word, detects it falsely, or uses too much CPU
source: ovos_ww_plugin_loom/families.py, benchmarks/results/cpu.json
generated: the CPU table, by docs/img/plot_cpu.py
verify: pytest -q tests/test_docs.py
see: how-it-works.md
-->

This page helps you when the plugin misses the wake word, answers when nobody spoke to it, or uses too much CPU. Change one setting at a time, and restart the listener after each change.

## The plugin misses the wake word

| Family | Change |
| :--- | :--- |
| `precise` | Raise `sensitivity` from `0.5` to `0.6`, then `0.7`. |
| `microwakeword` | Lower `threshold` in steps of `0.05` from the value of the model. |
| `openwakeword` | Lower `threshold` from `0.5` to `0.4`, then `0.3`. |

Then compare another family on the same phrase. "Hey mycroft" is in all three families, and "hey jarvis" and "alexa" are in two. The [detection rates](models.md#detection-rates) show large differences between them.

When no model detects you, examine the microphone first. Record a clip and run the [WAV test](getting-started.md#test-a-model-on-a-wav-file) on it.

## The plugin detects words that nobody said

| Family | Change |
| :--- | :--- |
| `precise` | Raise `trigger_level` to `10`, so that a detection needs 3 active scores and not 2. Then lower `sensitivity` to `0.4`. |
| `microwakeword` | Raise `threshold`, up to `0.99`. |
| `openwakeword` | Raise `threshold` to `0.6`, then `0.7`. |

Keep `vad_pre_wake_enabled` at `true` in `listener`, which is the default. The listener then runs the wake word only after the VAD hears speech, and noise causes fewer false detections.

## Use less CPU

<!-- cpu-figure:start -->
![CPU load on a Raspberry Pi 4 Model B Rev 1.4 at the default hop_ms: Precise 3.7 %, microWakeWord 28.2 %, openWakeWord 33.0 % of one core.](img/cpu.png)
<!-- cpu-figure:end -->

`img/plot_cpu.py` makes this figure and the table from `benchmarks/results/cpu.json`. The load is the CPU time divided by the length of the audio, and 100 % is one full core.

<!-- cpu:start -->
Measured on a Raspberry Pi 4 Model B Rev 1.4 with loom-py-rt 1.0.0. `*` marks the default.

| Family | Model | `hop_ms` | `threads` | Another program uses one core | CPU load | Elapsed time for each second of audio |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `precise` | `hey_mycroft` | 50 | 1 | no | 4.4 % | 44 ms |
| `precise` | `hey_mycroft` | 100 | 1 | no | 3.7 % | 37 ms |
| `precise` | `hey_mycroft` | 200* | 1 | no | 3.7 % | 37 ms |
| `precise` | `hey_mycroft` | 400 | 1 | no | 3.3 % | 33 ms |
| `microwakeword` | `okay_nabu` | 30 | 1 | no | 81.3 % | 817 ms |
| `microwakeword` | `okay_nabu` | 60 | 1 | no | 41.4 % | 416 ms |
| `microwakeword` | `okay_nabu` | 90* | 1 | no | 28.2 % | 284 ms |
| `microwakeword` | `okay_nabu` | 180 | 1 | no | 13.8 % | 139 ms |
| `openwakeword` | `alexa` | 80* | 1 | no | 33.0 % | 332 ms |
| `openwakeword` | `alexa` | 160 | 1 | no | 32.7 % | 329 ms |
| `openwakeword` | `alexa` | 240 | 1 | no | 32.2 % | 324 ms |
| `precise` | `hey_mycroft` | 200 | 4 | no | 13.4 % | 56 ms |
| `precise` | `hey_mycroft` | 200 | 1 | yes | 3.8 % | 38 ms |
| `precise` | `hey_mycroft` | 200 | 4 | yes | 1221.8 % | 4125 ms |
| `microwakeword` | `okay_nabu` | 90 | 4 | no | 40.7 % | 218 ms |
| `microwakeword` | `okay_nabu` | 90 | 1 | yes | 28.4 % | 285 ms |
| `microwakeword` | `okay_nabu` | 90 | 4 | yes | 674.0 % | 2398 ms |
| `openwakeword` | `alexa` | 80 | 4 | no | 63.3 % | 194 ms |
| `openwakeword` | `alexa` | 80 | 1 | yes | 33.2 % | 332 ms |
| `openwakeword` | `alexa` | 80 | 4 | yes | 1733.7 % | 5872 ms |
<!-- cpu:end -->

1. Select `precise` when the phrase permits it. It has the lowest load, because it computes one small frame for each 50 ms and reuses the older frames.
2. Raise `hop_ms`. The plugin then makes fewer scores. The detection comes later, by up to one hop. For Precise it also changes the trigger: a larger `hop_ms` detects fewer words, and a smaller one gives many more false detections. Compare on your own audio before you change it. For microWakeWord the load falls in proportion, because each score computes a full window. For Precise and openWakeWord the load stays almost the same, because the feature graphs run for all the audio.
3. Keep `threads` at `1`. With `4` threads the result is the same and the CPU load is higher. When another program uses one of the cores, the threads wait for each other, and the plugin becomes slower than real time.

The default `vad_pre_wake_enabled` also helps, because the wake word does not run in silence.

## hop_ms and the trigger

`hop_ms` changes how many scores a detection needs:

- **Precise:** `trigger_level` and the lockout count steps of 50 ms. The plugin converts them to hops, with a minimum of 2 active scores, so one wrong score cannot cause a detection. At the default `hop_ms` of `200`, each `trigger_level` from `0` to `9` gives 2 active scores, `10` to `12` give 3, and `13` gives 4.
- **microWakeWord:** the average covers about the same time at each `hop_ms`. The default of `90` needs 2 scores. From `105` for a version 2 model, or `131` for a version 1 model, one score is sufficient for a detection, so a wrong score has more effect.
- **openWakeWord:** one score at or above `threshold` is a detection.

---
[← Configuration](configuration.md) · [Home](index.md) · [How it works →](how-it-works.md)

# How it works
<!-- agent-hint
covers: how the plugin turns audio into a detection, and the graphs and trigger rule of each family
source: ovos_ww_plugin_loom/families.py
generated: no
verify: pytest -q tests/test_docs.py
see: development.md
-->

This page explains the path from audio to a detection. You do not need it to use the plugin.

```mermaid
flowchart LR
  A[listener chunk] --> B[family buffer]
  B -->|each hop| C[feature graphs]
  C --> D[classifier graph]
  D --> E[trigger rule]
  E -->|fires| F[found flag]
  F --> G[listener reads the flag]
```

The listener calls two methods:

1. `update(chunk)` takes 16-bit mono PCM at 16 kHz, in chunks of any size. The family buffers the audio and scores it at each hop.
2. `found_wake_word()` returns the found flag and clears it. After a detection it also clears the audio and feature buffers, so the same audio cannot cause two detections.

`reset()` clears the buffers, the flag and the trigger state.

When the plugin loads, it runs each graph one time on silence. The verifier of `hey_jarvis` is the one exception. The first real score then has no extra delay. The buffers start with the features of silence, so the plugin can detect a word from the first second.

## Precise

| Graph | Input | Output |
| :--- | :--- | :--- |
| `precise_frame.gguf` | 1600 samples (100 ms) | 13 MFCC values |
| `<model>_classifier.gguf` | the last 29 frames | the probability of the wake word |

The plugin makes one frame for each 800 samples (50 ms), and keeps the last 29 frames (1.5 s). At each hop the classifier scores these frames.

1. A threshold decoder spreads the probability over the range from 0 to 1. It uses the same formula as Mycroft Precise.
2. A score above `1 - sensitivity` is active. An active score raises a counter, and an inactive score lowers it.
3. The trigger fires when the counter reaches `updates`. It then waits for `lockout` updates. An active score in that time starts the wait again, so one long wake word gives one detection.

```text
updates = max(2, round((trigger_level + 1) * 50 / hop))
lockout = max(1, round(8 * 50 / hop))
```

`hop` is `hop_ms` rounded to whole frames of 50 ms. With the defaults, two active scores at a distance of 200 ms fire the trigger, and the lockout is 400 ms.

The trigger rule is the one of `ovos-ww-plugin-precise-onnx`, but the timing is not. That plugin makes one update for each chunk of the listener. With the default chunk of 128 ms it needs 512 ms of active scores, and its lockout is 1024 ms. This plugin fires on a shorter active period, so it detects more words and also gives more false detections. The chunk size has no effect on it. [Models](models.md#detection-rates) compares the two on the same clips.

## microWakeWord

A microWakeWord model is one graph. It takes a fixed window of audio and contains the feature front end and the classifier. The window is 24160 to 32800 samples (1.5 to 2.1 s), and the plugin reads its length from the model.

The original runs on a stream, one step at a time: 30 ms for a version 2 model and 20 ms for a version 1 model. The plugin scores the full last window at each hop instead, with the hop rounded to whole steps. It averages the last scores over about the same time as the original:

```text
scores = max(1, round(sliding_window / steps_per_hop))
```

The trigger fires when it has this number of scores and their average is at or above `threshold`. After a detection the average starts again.

A window starts without the noise estimate of the earlier audio, which the original has. Single scores can thus differ from the original.

## openWakeWord

An openWakeWord model uses three graphs, on chunks of 1280 samples (80 ms):

| Graph | Input | Output |
| :--- | :--- | :--- |
| `oww_melspectrogram_1760.gguf` | the chunk and the 480 samples before it | 8 mel frames of 32 values |
| `oww_embedding_76x32.gguf` | the last 76 mel frames | 96 values |
| `<model>.gguf` | the last 16, 22 (`weather`) or 34 (`timer`) embeddings | the class probabilities |

The first two graphs run for each chunk. The classifier runs at each hop. The trigger fires when the score is at or above `threshold`.

- `timer` has one class for each timer length. Its score is the highest probability of these classes.
- `hey_jarvis` has a second model, the verifier. When the score is 0.5 or more, the verifier scores the same embeddings, and its score replaces the first one.

---
[← Tuning](tuning.md) · [Home](index.md) · [Development →](development.md)

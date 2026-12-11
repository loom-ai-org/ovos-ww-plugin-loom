# ovos-ww-plugin-loom

An OVOS wake word plugin that runs on CPUs without onnxruntime, for example the ARMv6 CPU of a Raspberry Pi Zero W.

[loom.cpp](https://github.com/loom-ai-org/loom.cpp) streams the features of [WakeHuBERT tiny](https://huggingface.co/loom-ai-org/wakehubert-tiny-loom). A [wakeforge](https://huggingface.co/OpenVoiceOS/wakehubert-wakewords) GRU head scores the last 1.5 s of features in numpy. The plugin reads the weights of the head from its ONNX file and does not need onnx or onnxruntime.

## Configuration

```json
"hotwords": {
  "hey_mycroft": {
    "module": "ovos-ww-plugin-loom",
    "model": "wakehubert_hey_mycroft_streaming",
    "listen": true
  }
}
```

| Key | Default | Function |
| :--- | :--- | :--- |
| `model` | `wakehubert_<key phrase>_streaming` | A head name in `OpenVoiceOS/wakehubert-wakewords`, a URL or a path |
| `featurizer_repo` | `loom-ai-org/wakehubert-tiny-loom` | The Hugging Face repository of the featurizer |
| `featurizer_file` | `wakehubert-tiny-f32.gguf` | The featurizer file |
| `threshold` | the `default_threshold` of the head | The probability for a detection |
| `hop_frames` | 4 | Score the window after this number of new 20 ms frames |
| `push_ms` | 1000 | Audio to collect before each push to the featurizer. Each push runs the featurizer over its 2.44 s receptive field, so short pushes cost more CPU and long pushes add latency |
| `trigger_level` | 1 | The number of scores in a sequence over the threshold for a detection |

Use the `_streaming` heads. They are trained on streamed features, which loom gives.

## Tests

`tests/data` must hold the head `wakehubert_hey_mycroft_streaming.onnx`, clips `hey_mycroft_*.wav` and `jfk.wav`. The tests compare the numpy head with onnxruntime, and stream the clips through the plugin.

## License

MIT

## Performance

CPU time for each second of audio on a Raspberry Pi Zero W (ARMv6, 1 GHz), loom-py-rt 1.0.0, `wakehubert-tiny-f32.gguf`:

| Work | CPU s per audio s |
| :--- | :--- |
| Featurizer, one call over a 10 s clip | 0.25 |
| Featurizer stream, 1 s pushes | 0.75 |
| Featurizer stream, 2 s pushes | 0.56 |
| GRU head, one score of 75 frames | 0.118 s per score |

Each stream push runs the featurizer over its 2.44 s receptive field. On this CPU the plugin does not run in real time together with a VAD. A Raspberry Pi Zero 2 W or faster is necessary.

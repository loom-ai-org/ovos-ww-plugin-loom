"""The wakeforge GRU head in numpy, read from its ONNX file without onnx or onnxruntime.

The head scores a window of WakeHuBERT frames: a GRU (hidden 128, PyTorch
gate layout, linear_before_reset), the mean of its outputs over time, then
fc1 + ReLU + fc2, then the calibration ``logit * calib_a + calib_b``.
"""
import struct
from collections import deque

import numpy as np

_FLOAT = 1  # TensorProto.FLOAT


def _varint(buf: bytes, pos: int):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes):
    """Yield (field number, wire type, value) of one protobuf message."""
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            size, pos = _varint(buf, pos)
            value, pos = buf[pos:pos + size], pos + size
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"protobuf wire type {wire} is not supported")
        yield field, wire, value


def _tensor(buf: bytes):
    dims, name, raw, floats, dtype = [], "", b"", [], None
    for field, wire, value in _fields(buf):
        if field == 1:  # dims, packed or not
            if wire == 2:
                pos = 0
                while pos < len(value):
                    d, pos = _varint(value, pos)
                    dims.append(d)
            else:
                dims.append(value)
        elif field == 2:
            dtype = value
        elif field == 4:  # float_data
            if wire == 2:
                floats.extend(struct.unpack(f"<{len(value) // 4}f", value))
            else:
                floats.append(struct.unpack("<f", value)[0])
        elif field == 8:
            name = value.decode()
        elif field == 9:
            raw = value
    if dtype != _FLOAT:
        raise ValueError(f"tensor {name} is not float32")
    data = np.frombuffer(raw, "<f4") if raw else np.array(floats, np.float32)
    return name, data.reshape(dims).astype(np.float32)


def read_onnx(path: str):
    """Return (initializers by name, GRU input names, metadata dict) of an ONNX model."""
    with open(path, "rb") as f:
        model = f.read()
    weights, gru_inputs, meta = {}, [], {}
    for field, _, value in _fields(model):
        if field == 7:  # graph
            for gfield, _, gvalue in _fields(value):
                if gfield == 5:  # initializer
                    name, array = _tensor(gvalue)
                    weights[name] = array
                elif gfield == 1:  # node
                    node = list(_fields(gvalue))
                    if any(f == 4 and v == b"GRU" for f, _, v in node):
                        gru_inputs = [v.decode() for f, _, v in node if f == 1]
        elif field == 14:  # metadata_props
            kv = {f: v.decode() for f, _, v in _fields(value)}
            meta[kv.get(1, "")] = kv.get(2, "")
    return weights, gru_inputs, meta


class GRUHead:
    def __init__(self, path: str):
        weights, gru_inputs, self.meta = read_onnx(path)
        self.window = int(self.meta.get("window_frames", 75))
        # GRU inputs: X, W, R, B, sequence_lens, initial_h
        w_in, w_rec, bias = (weights[n] for n in gru_inputs[1:4])
        self.hidden = w_rec.shape[1] // 3
        self.w_in = w_in[0].T.copy()            # (dim, 3H), gates z r n
        self.w_rec = w_rec[0].T.copy()          # (H, 3H)
        self.b_in = bias[0, :3 * self.hidden]
        self.b_rec = bias[0, 3 * self.hidden:]
        self.fc1_w = weights["head.fc1.weight"].T.copy()
        self.fc1_b = weights["head.fc1.bias"]
        self.fc2_w = weights["head.fc2.weight"][0]
        self.fc2_b = float(weights["head.fc2.bias"][0])
        if self.meta.get("calibrated") == "1":
            self.calib_a = float(self.meta["calib_a"])
            self.calib_b = float(self.meta["calib_b"])
        else:
            self.calib_a, self.calib_b = 1.0, 0.0
        self.threshold = float(self.meta.get("default_threshold", 0.5))
        self.streamed = self.meta.get("featurizer_features") == "streamed"
        # input projections of the frames in the window, each computed once
        self.proj = deque(maxlen=self.window)

    def push(self, frames) -> None:
        """Add feature frames (n, dim) to the window."""
        for x in np.asarray(frames, np.float32) @ self.w_in + self.b_in:
            self.proj.append(x)

    def ready(self) -> bool:
        return len(self.proj) == self.window

    def clear(self) -> None:
        self.proj.clear()

    def logit(self) -> float:
        """Calibrated logit of the current window."""
        H = self.hidden
        h = np.zeros(H, np.float32)
        total = np.zeros(H, np.float32)
        for x in self.proj:
            rec = h @ self.w_rec + self.b_rec
            zr = 1.0 / (1.0 + np.exp(-(x[:2 * H] + rec[:2 * H])))
            n = np.tanh(x[2 * H:] + zr[H:] * rec[2 * H:])
            h = n + zr[:H] * (h - n)
            total += h
        mean = total / len(self.proj)
        hid = np.maximum(mean @ self.fc1_w + self.fc1_b, 0.0)
        return float(hid @ self.fc2_w + self.fc2_b) * self.calib_a + self.calib_b

    def score(self) -> float:
        return 1.0 / (1.0 + np.exp(-self.logit()))

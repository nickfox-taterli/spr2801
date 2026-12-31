"""Portable quantized checkpoint and NumPy CPU reference for Tiny2801."""

from pathlib import Path

import numpy as np


def export(checkpoint, path):
    from .network import load

    net, labels = load(checkpoint)
    parts = dict(
        labels=np.asarray(labels),
        bits=np.asarray(net.bits),
        shifts=np.asarray(net.shifts),
        fc=net.fc.weight.detach().numpy(),
        bias=net.fc.bias.detach().numpy(),
    )
    for i, (w, b) in enumerate(net.filters(), start=1):
        parts[f"w{i}"] = w.detach().numpy()
        parts[f"b{i}"] = b.detach().numpy()
    validate(parts)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **parts)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        weights = dict(data)
    validate(weights)
    return weights


def layout(p):
    # (sublayers per block, physical channel counts). Profiles tested on the stick.
    profiles = {
        2: ((1, 1), (128, 512)),
        5: ((1,) * 5, (64, 128, 128, 128, 512)),
        13: ((2, 2, 3, 3, 3), (64, 128, 256, 512, 512)),
    }
    if p["bits"].ndim != 1 or len(p["bits"]) not in profiles:
        raise ValueError("Expected a 2, 5 or 13-convolution profile")
    return profiles[len(p["bits"])]


def image_size(p):
    return 28 if len(p["bits"]) == 2 else 224


def validate(p):
    labels = p["labels"]
    if (
        labels.ndim != 1
        or not 2 <= len(labels) <= 1000
        or labels.dtype.kind != "U"
        or len(set(labels)) != len(labels)
        or any(not s or not s.isprintable() for s in labels)
    ):
        raise ValueError("Expected 2..1000 distinct printable labels")
    blocks, widths = layout(p)
    bits, shifts = p["bits"], p["shifts"]
    if bits.dtype.kind not in "iu" or not np.isin(bits, [1, 3]).all():
        raise ValueError("Mask sizes must be 1 or 3")
    if (
        shifts.shape != bits.shape
        or shifts.dtype.kind not in "iu"
        or not np.isin(shifts, range(13)).all()
    ):
        raise ValueError("Expected shifts in 0..12")
    if len(bits) == 13 and list(bits) != [3] * 7 + [1] * 6:
        raise ValueError("The VGG16 profile requires seven 3-bit then six 1-bit masks")
    if p["w1"].ndim != 4 or p["w1"].shape[1] not in (1, 3):
        raise ValueError("Expected 1 or 3 input channels")
    channels = p["w1"].shape[1]
    shapes = {}
    i = 0
    for count, max_out in zip(blocks, widths):
        for _ in range(count):
            i += 1
            if p[f"w{i}"].ndim != 4:
                raise ValueError(f"conv{i}: expected OIHW tensor")
            out = len(p[f"w{i}"])
            if not 1 <= out <= max_out:
                raise ValueError(f"conv{i}: output channel count must be in 1..{max_out}")
            shapes[f"w{i}"] = (out, channels, 3, 3)
            shapes[f"b{i}"] = (out,)
            channels = out
    shapes.update(fc=(len(labels), channels * 49), bias=(len(labels),))
    for name, shape in shapes.items():
        a = p[name]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"{name}: expected finite float32 {shape}")
    for i, (bits, shift) in enumerate(zip(p["bits"], p["shifts"]), 1):
        w = np.abs(p[f"w{i}"]) * 2 ** int(shift)
        b = np.abs(p[f"b{i}"]) * 2 ** int(shift)
        if (
            not np.array_equal(w, np.round(w))
            or not np.array_equal(b, np.round(b))
            or b.max() > (2047 if bits == 1 else 131071)
        ):
            raise ValueError(f"conv{i}: invalid fixed point data")
        scale = w.max(axis=(2, 3), keepdims=True) / (1 if bits == 1 else 4)
        valid = w == scale
        if bits == 3:
            valid |= (w == 0) | (w == 2 * scale) | (w == 4 * scale)
        if not valid.all() or scale.max() > 2047 or not np.array_equal(scale, np.round(scale)):
            raise ValueError(f"conv{i}: invalid {bits}-bit kernel")


def reference(p, pixels):
    """Return NCHW feature maps. Batch sizes of 32..128 work well."""
    x = ((pixels.astype(np.uint16) + 4) >> 3).clip(0, 31).astype(np.float32)
    ends = set(np.cumsum(layout(p)[0]))
    for i in range(1, len(p["bits"]) + 1):
        n, c, h, w = x.shape
        a = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(a, (3, 3), axis=(2, 3))
        matrix = windows.transpose(0, 2, 3, 1, 4, 5).reshape(-1, c * 9)
        y = matrix @ p[f"w{i}"].reshape(-1, c * 9).T + p[f"b{i}"]
        y = np.floor(y.clip(0, 31) + 0.5)
        if i in ends:
            x = y.reshape(n, h // 2, 2, w // 2, 2, -1).max(axis=(2, 4)).transpose(0, 3, 1, 2)
        else:
            x = y.reshape(n, h, w, -1).transpose(0, 3, 1, 2)
    return x.astype(np.uint8)


def logits(p, features):
    return (features.reshape(len(features), -1).astype(np.float32) / 31) @ p["fc"].T + p["bias"]

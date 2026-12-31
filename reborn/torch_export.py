"""Export eval-mode PyTorch Sequential models to the portable 28x28 or 224x224 profile."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.modules.utils import _pair

from .network import quantize
from .weights import validate


def _layers(net):
    # Deliberately don't walk arbitrary modules: module registration order is not a graph.
    if type(net) is not nn.Sequential:
        raise TypeError("Only plain nn.Sequential is supported. Branches require a custom model.")
    for layer in net:
        if type(layer) is nn.Sequential:
            yield from _layers(layer)
        elif type(layer) not in (nn.Identity, nn.Dropout, nn.Dropout2d):
            yield layer


def parse(net):
    if any(m.training for m in net.modules()):
        raise ValueError("Call model.eval() before export")
    ops = list(_layers(net))
    blocks = []
    block = []
    i = 0
    while i < len(ops):
        op = ops[i]
        if type(op) is nn.Conv2d:
            if (
                op.kernel_size != (3, 3)
                or op.stride != (1, 1)
                or op.padding != (1, 1)
                or op.padding_mode != "zeros"
                or op.dilation != (1, 1)
                or op.groups != 1
            ):
                raise ValueError(f"layer {i}: expected dense Conv2d(3x3, stride=1, padding=1), got {op}")
            i += 1
            if i < len(ops) and type(ops[i]) is nn.BatchNorm2d:
                if not ops[i].track_running_stats:
                    raise ValueError(f"layer {i}: BatchNorm needs running statistics")
                op = torch.nn.utils.fusion.fuse_conv_bn_eval(op, ops[i])
                i += 1
            if i >= len(ops) or type(ops[i]) is not nn.ReLU:
                raise ValueError(f"layer {i}: each convolution needs a ReLU")
            block.append(op)
        elif type(op) is nn.MaxPool2d:
            if (
                not block
                or _pair(op.kernel_size) != (2, 2)
                or _pair(op.stride) != (2, 2)
                or _pair(op.padding) != (0, 0)
                or _pair(op.dilation) != (1, 1)
                or op.ceil_mode
                or op.return_indices
            ):
                raise ValueError(f"layer {i}: expected non-overlapping 2x2 max pool")
            blocks.append(block)
            block = []
        elif type(op) is nn.Flatten:
            break
        else:
            raise ValueError(f"layer {i}: unsupported {op}")
        i += 1
    sizes = [len(b) for b in blocks]
    if block or sizes not in ([1] * 2, [1] * 5, [2, 2, 3, 3, 3]):
        raise ValueError(f"Expected blocks with 1/1, 1/1/1/1/1 or 2/2/3/3/3 convolutions, got {sizes}")
    if (
        len(ops) - i != 2
        or type(ops[i]) is not nn.Flatten
        or ops[i].start_dim != 1
        or ops[i].end_dim not in (-1, 3)
        or type(ops[-1]) is not nn.Linear
    ):
        raise ValueError("End the network with Flatten(1), Linear(channels*7*7, classes)")
    return blocks, ops[-1]


@torch.no_grad()
def export_sequential(net, calibration, labels, dest, *, bits=None):
    """Calibrate on [0,1] NCHW BGR or grayscale images, shape N x (1 or 3) x H x W.

    The input is the actual normalized pixel tensor before the first convolution.
    No implicit channel reorder, subtraction or standard deviation normalization.
    """
    blocks, fc = parse(net)
    nconv = sum(map(len, blocks))
    masks = list(bits) if bits is not None else ([3] * nconv if nconv in (2, 5) else [3] * 7 + [1] * 6)
    if len(masks) != nconv:
        raise ValueError("One mask width per convolution is required")
    size = 28 if nconv == 2 else 224
    x = calibration
    if (
        x.ndim != 4
        or x.shape[0] < 1
        or x.shape[1] not in (1, 3)
        or x.shape[2:] != (size, size)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError(
            "Expected finite float32 NCHW [0,1] BGR or grayscale calibration data matching network resolution"
        )
    p = {"labels": np.asarray(labels), "bits": np.asarray(masks)}
    prev = 1.0
    shifts = []
    idx = 0
    # Convert each observed ReLU cap to 31 and carry the scale into the next layer.
    for block in blocks:
        for conv in block:
            bits_i = masks[idx]
            idx += 1
            x = conv(x).relu()
            cap = float(x.amax())
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError(f"conv{idx} has no positive finite activation, check calibration data")
            weight = conv.weight * (prev / cap)
            bias = weight.new_zeros(conv.out_channels) if conv.bias is None else conv.bias * (31 / cap)
            bound = 2047 if bits_i == 1 else 131071
            room = min(
                2047 / max(float(weight.abs().max()), 1e-12), bound / max(float(bias.abs().max()), 1e-12)
            )
            if room < 1:
                raise ValueError(f"conv{idx}: fixed-point overflow")
            shift = min(12, math.floor(math.log2(room)))
            shifts.append(shift)
            w, b = quantize(weight, bias, bits_i, shift)
            p[f"w{idx}"] = w.cpu().numpy()
            p[f"b{idx}"] = b.cpu().numpy()
            prev = cap
        x = torch.nn.functional.max_pool2d(x, 2)
    p["shifts"] = np.asarray(shifts)
    p["fc"] = (fc.weight * prev).cpu().numpy()
    p["bias"] = fc.bias.cpu().numpy() if fc.bias is not None else np.zeros(fc.out_features, np.float32)
    validate(p)
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **p)

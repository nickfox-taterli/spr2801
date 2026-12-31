"""Small, strict importer for feed-forward ONNX classifiers. No pickle or external tensors."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn

from .data import picture
from .torch_export import export_sequential, parse


def read_graph(path):
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer):
        raise ValueError("Only single-file ONNX with inline weights is supported")
    if graph.sparse_initializer or model.functions:
        raise ValueError("No sparse weights or local functions")
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Expected one input and one output")
    if any(o.domain not in ("", "ai.onnx") or o.version < 11 for o in model.opset_import):
        raise ValueError("Expected standard ONNX opset >= 11")
    onnx.checker.check_model(model)
    tensor = graph.input[0].type.tensor_type
    shape = [d.dim_value for d in tensor.shape.dim]
    if (
        tensor.elem_type != onnx.TensorProto.FLOAT
        or len(shape) != 4
        or shape[1] not in (1, 3)
        or shape[2] != shape[3]
        or shape[2] not in (28, 224)
    ):
        raise ValueError("Expected float NCHW, channels 1 or 3, size 28 or 224")
    constants = {}
    for t in graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"Expected float32 weights, got {t.name}")
        constants[t.name] = torch.from_numpy(numpy_helper.to_array(t).copy())
    current = graph.input[0].name
    layers = []
    for i, node in enumerate(graph.node):
        op = node.op_type
        tag = f"ONNX {i} {node.name or op}"
        attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if len(node.output) != 1 or node.domain not in ("", "ai.onnx"):
            raise ValueError(f"{tag}: expected standard single-output operator")
        if op == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]
            continue
        if op == "Transpose" and node.input[0] in constants:
            w = constants[node.input[0]]
            if w.ndim != 2 or attr.get("perm", [1, 0]) != [1, 0]:
                raise ValueError(f"{tag}: only constant matrix transpose is supported")
            constants[node.output[0]] = w.T
            continue
        if (
            not node.input
            or node.input[0] != current
            or any(v and v not in constants for v in node.input[1:])
        ):
            raise ValueError(f"{tag}: branches and dynamic parameters are unsupported")
        args = [constants.get(name) for name in node.input[1:]]
        if op in ("Conv", "MaxPool"):
            stride, pad, size = (1, 1, 3) if op == "Conv" else (2, 0, 2)
            if (
                attr.get("kernel_shape", [size, size]) != [size, size]
                or attr.get("pads", [0] * 4) != [pad] * 4
                or attr.get("strides", [1, 1]) != [stride, stride]
                or attr.get("dilations", [1, 1]) != [1, 1]
                or attr.get("auto_pad", b"NOTSET") != b"NOTSET"
                or attr.get("group", 1) != 1
                or attr.get("ceil_mode", 0) != 0
            ):
                raise ValueError(f"{tag}: unsupported kernel/padding/stride/groups")
        if op == "Conv":
            w = args[0]
            if w.ndim != 4 or w.shape[-2:] != (3, 3):
                raise ValueError(f"{tag}: expected 3x3 filters")
            bias = args[1] if len(args) == 2 else None
            conv = nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1, bias=bias is not None)
            conv.weight = nn.Parameter(w)
            if bias is not None:
                conv.bias = nn.Parameter(bias)
            layers.append(conv)
        elif op == "BatchNormalization":
            if attr.get("training_mode", 0):
                raise ValueError(f"{tag}: training mode not supported")
            scale, offset, mean, var = args
            bn = nn.BatchNorm2d(len(mean), eps=attr.get("epsilon", 1e-5))
            bn.weight, bn.bias = nn.Parameter(scale), nn.Parameter(offset)
            bn.running_mean, bn.running_var = mean, var
            layers.append(bn)
        elif op == "Relu":
            layers.append(nn.ReLU())
        elif op == "MaxPool":
            layers.append(nn.MaxPool2d(2))
        elif op == "Flatten" and attr.get("axis", 1) == 1:
            layers.append(nn.Flatten())
        elif op in ("Gemm", "MatMul") and not attr.get("transA", 0):
            w = args[0] if attr.get("transB", 0) else args[0].T
            if w.ndim != 2:
                raise ValueError(f"{tag}: expected matrix weights")
            bias = args[1] if len(args) == 2 else None
            dense = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None)
            dense.weight = nn.Parameter(w * attr.get("alpha", 1.0))
            if bias is not None:
                if tuple(bias.shape) not in ((len(w),), (1, len(w))):
                    raise ValueError(f"{tag}: expected one bias per output")
                dense.bias = nn.Parameter(bias.flatten() * attr.get("beta", 1.0))
            layers.append(dense)
        elif op == "Identity":
            pass
        elif op == "Softmax" and i == len(graph.node) - 1 and attr.get("axis", -1) in (-1, 1):
            pass  # SDK supplies its own final softmax.
        else:
            raise ValueError(f"{tag}: unsupported {op}")
        current = node.output[0]
    if current != graph.output[0].name or not layers or type(layers[-1]) is not nn.Linear:
        raise ValueError("Expected a terminal Gemm or MatMul classifier")
    net = nn.Sequential(*layers).eval()
    blocks, _ = parse(net)
    if shape[2] != 7 * 2 ** len(blocks) or shape[1] != net[0].in_channels:
        raise ValueError("Input shape does not match the convolution blocks")
    return net, shape[1], shape[2]


def convert(path, calibration, dest, labels=None, bgr=False):
    torch.set_num_threads(2)
    model, channels, size = read_graph(path)
    calibration = Path(calibration)
    images = (
        [calibration]
        if calibration.is_file()
        else sorted(
            p
            for p in calibration.rglob("*")
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        )
    )
    if not images:
        raise ValueError("No calibration images")
    if channels == 3 and not bgr:
        with torch.no_grad():
            model[0].weight.copy_(model[0].weight.flip(1))
    names = (
        Path(labels).read_text().splitlines()
        if labels
        else [str(i) for i in range(model[-1].out_features)]
    )
    # Sample across the directory tree instead of calibrating on just the first class.
    indices = np.linspace(0, len(images) - 1, min(len(images), 16), dtype=int)
    pixels = np.stack([picture(images[i], channels, size=size) for i in indices])
    export_sequential(model, torch.from_numpy(pixels).float() / 255, names, dest)
    print(f"ONNX -> {dest} ({min(len(images), 16)} calibration images)")

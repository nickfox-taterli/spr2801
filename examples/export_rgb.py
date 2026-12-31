"""Reproducible 224x224 RGB fixture, testing BN folding, color order and chip output.
Run from the project root with python -m examples.export_rgb [--vgg].
"""

import argparse
from pathlib import Path

import torch
from .colors import generate, LABELS
from torch import nn
from reborn.torch_export import export_sequential


def example(vgg=False, onnx=False):
    root = Path("runs/vgg" if vgg else "runs/rgb")
    torch.manual_seed(2801)
    torch.set_num_threads(2)
    layers = []
    # Three channels stay independent. Positive 3x3 box filters can use 1-bit masks.
    for n in [2, 2, 3, 3, 3] if vgg else [1] * 5:
        for _ in range(n):
            conv = nn.Conv2d(3, 3, 3, padding=1, bias=False)
            with torch.no_grad():
                conv.weight.zero_()
                for i in range(3):
                    conv.weight[i, i].fill_(1 / 9)
            layers.extend([conv, nn.BatchNorm2d(3), nn.ReLU()])
        layers.append(nn.MaxPool2d(2))
    fc = nn.Linear(3 * 49, 3, bias=False)
    with torch.no_grad():
        fc.weight.copy_(torch.eye(3).repeat_interleave(49, dim=1) / 5)
    net = nn.Sequential(*layers, nn.Flatten(), fc).eval()
    labels = LABELS
    x = torch.eye(3)[:, :, None, None].expand(3, 3, 224, 224).contiguous()
    export_sequential(net, x, labels, root / "weights.npz")
    if onnx:
        torch.onnx.export(
            net, x[:1], root / "colors.onnx", opset_version=17, dynamo=False, do_constant_folding=False
        )
        (root / "labels.txt").write_text("\n".join(labels) + "\n")
    generate(root)
    print(f"Exported {root}/weights.npz, 36 synthetic training and nine test images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vgg", action="store_true")
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    example(args.vgg, args.onnx)

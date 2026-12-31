"""PyTorch quantization-aware training for the 2801. No vendor imports."""

from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .data import dataset


def ste(x, discrete):
    # Forward is an exact multiple of 2^-shift. Backward treats rounding as identity.
    return discrete.detach() + (x - x.detach())


def round_away(x):
    return x.sign() * (x.abs() + 0.5).floor()


def quantize(weight, bias, bits, shift):
    """One shared scale per OIHW 3x3 kernel, plus a layer-wide fixed point shift."""
    if bits not in (1, 3) or not 0 <= shift <= 12:
        raise ValueError("2801 expects 1/3 bit masks and a shift in 0..12")
    with torch.no_grad():
        levels = 2**shift
        if bits == 1:
            step = weight.abs().mean((-1, -2), keepdim=True)
            code = torch.where(weight >= 0, 1.0, -1.0)
        else:
            step = weight.abs().amax((-1, -2), keepdim=True) / 4
            # Nearest signed level in {0,1,2,4}. Zero kernels stay zero.
            magnitude = weight.abs() / step.clamp_min(1e-12)
            code = weight.sign() * torch.where(
                magnitude >= 3, 4.0, (magnitude + 0.5).floor().clamp_max(2)
            )
        step = round_away(step * levels).clamp(0, 2047) / levels
        bound = (1 << (11 if bits == 1 else 17)) - 1
        b = round_away(bias * levels).clamp(-bound, bound) / levels
    return ste(weight, code * step), ste(bias, b)


class Tiny2801(nn.Module):
    """The first three identity + pool stages on silicon undo 8x nearest upsampling."""

    def __init__(self, channels, classes, bits=(3, 3), shifts=(10, 10)):
        super().__init__()
        self.bits, self.shifts = tuple(bits), tuple(shifts)
        self.conv1 = nn.Conv2d(channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 7 * 7, classes)
        for layer in (self.conv1, self.conv2):
            nn.init.zeros_(layer.bias)

    def filters(self):
        return [
            quantize(layer.weight, layer.bias, bits, shift)
            for layer, bits, shift in zip((self.conv1, self.conv2), self.bits, self.shifts, strict=True)
        ]

    def features(self, pixels):
        x = ((pixels.float() + 4) / 8).floor().clamp_max(31)
        for w, b in self.filters():
            x = F.conv2d(x, w, b, padding=1).clamp(0, 31)
            x = F.max_pool2d(ste(x, (x + 0.5).floor()), 2)
        return x

    def forward(self, x):
        return self.fc(self.features(x).flatten(1) / 31)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["format"] != "spr2801-tiny-v1":
        raise ValueError("不支持的检查点格式")
    model = Tiny2801(ck["channels"], len(ck["labels"]), ck["bits"], ck["shifts"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck["labels"]


def train(source, run, epochs=4, limit=0, channels=1, bits=(3, 3), threads=3, seed=2801):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    x, y, labels = dataset(source, "train", limit, channels)
    if len(set(y)) != len(labels):
        raise ValueError("训练样本没有覆盖全部类别，请提高 --limit")
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    net = Tiny2801(channels, len(labels), bits).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0005)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    print(
        f"PyTorch {torch.__version__} CPU | train={len(y)} classes={len(labels)} masks={bits} seed={seed}",
        flush=True,
    )
    for epoch in range(epochs):
        start = time.monotonic()
        correct = 0
        total_loss = 0.0
        for ids in torch.randperm(len(y)).split(128):
            scores = net(x[ids].contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(scores, y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            correct += int((scores.argmax(1) == y[ids]).sum())
            total_loss += float(loss.detach()) * len(ids)
        schedule.step()
        print(
            f"epoch={epoch + 1} loss={total_loss / len(y):.5f} train_acc={correct / len(y):.3%} "
            f"time={time.monotonic() - start:.1f}s",
            flush=True,
        )
        torch.save(
            dict(
                format="spr2801-tiny-v1",
                state=net.state_dict(),
                labels=labels,
                channels=channels,
                bits=net.bits,
                shifts=net.shifts,
                seed=seed,
                epoch=epoch + 1,
                examples=len(y),
            ),
            run / "checkpoint.tmp",
        )
        (run / "checkpoint.tmp").replace(run / "checkpoint.pt")

"""Encode quantized Reborn weights for the 2801 using NumPy only."""

import struct

import numpy as np

from .compiler import stages
from .weights import validate


def _put(words, value, start, length):
    """Insert a vector of unsigned fields in little-endian 96-bit records."""
    index, shift = divmod(start, 32)
    value = value.astype(np.uint32, copy=False)
    words[:, index] |= value << shift
    if shift + length > 32:
        words[:, index + 1] |= value >> (32 - shift)


def _pack(w, b, bits, shift):
    """Encode a physical convolution. Each record belongs to one output lane."""
    out, inc = w.shape[:2]
    inc = max(16, inc)
    count = 2 if bits == 3 else 4
    words = np.zeros((out * inc // count, 3), dtype="<u4")
    # Output lanes are interleaved in sets of 16. Each input group rotates
    # relative to its output lane, visiting i = o, o-1, ... modulo 16.
    o, i = np.nonzero(np.any(w, axis=(2, 3)))
    pos = (o // 16) * inc + (i // 16) * 16 + (o - i) % 16
    row = (pos // count) * 16 + o % 16
    powers = 1 << np.arange(9, dtype=np.int32)
    for slot in range(count):
        take = pos % count == slot
        if not take.any():
            continue
        index = row[take]
        group = words[index]
        kernel = (w[o[take], i[take]].reshape(-1, 9) * (1 << shift)).astype(np.int32)
        mag = np.abs(kernel)
        scale = np.min(mag, axis=1, where=mag != 0, initial=1 << 20)
        if bits == 3:
            # A kernel using only high levels can also use a smaller shared step.
            scale = np.where(scale > 2047, mag.max(axis=1) // 4, scale)
            code = mag // scale[:, None]
            _put(group, ((code == 1) | (code == 4)) @ powers, slot * 9, 9)
            _put(group, (code >= 2) @ powers, 18 + slot * 9, 9)
        _put(group, (kernel < 0) @ powers, (bits - 1) * 9 * count + slot * 9, 9)
        _put(group, scale, bits * 9 * count + slot * 12, 12)
        words[index] = group
    # Bias lives in the final record of each output, with the high six bits
    # preceding the low twelve when two 3-bit kernels share a record.
    bias = (b * (1 << shift)).astype(np.int32)
    last = words.reshape(out // 16, inc // count, 16, 3)[:, -1, :, 2]
    last |= ((bias & 4095).astype(np.uint32) << 20).reshape(-1, 16)
    if bits == 3:
        last |= (((bias >> 12) & 63).astype(np.uint32) << 14).reshape(-1, 16)
    return words.tobytes()


def encode(p):
    """Generate only the fixed five-block 224x224 profiles supported by Reborn."""
    validate(p)
    registers = [1, 0x2CA1]
    filters = bytearray()
    bank = 0
    for level, block in enumerate(stages(p)):
        w, _, bits, shift = block[0]
        out, inc = w.shape[:2]
        geometry = (224 >> level) | (max(16, inc) << 8) | (out << 19) | (1 << 30)
        mode = shift | (len(block) << 4) | (bank << 16) | ((1 - bank) << 27)
        if bits == 3:
            mode |= 1 << 30
        shifts = sum(layer[3] << (4 * j) for j, layer in enumerate(block[1:]))
        registers.extend((geometry, mode, shifts))
        bank ^= len(block) % 2
        for layer in block:
            filters.extend(_pack(*layer))
    header = struct.pack("<23I", *registers, *([0] * 6))
    size = 8339548 if len(p["bits"]) == 13 else 5242880
    if len(filters) + len(header) > size:
        raise ValueError("2801 filter memory exceeded")
    return (header + filters).ljust(size, b"\0")

"""Frame encoder/decoder for the 2801S eUSB transport. No I/O in this module."""

import numpy as np

from .data import planar224

WORD = np.dtype("<u4")
BLOCK_WORDS = 128
CHUNK_WORDS = 262144
READ_WORDS = 32768
FRAME_WORDS = (152960, 153344)
BOOT_WORDS = (5275776, 8372480)


def upload(program):
    """Construct the filter transfer and split at the bridge's 1 MiB boundary."""
    if len(program) not in (5242880, 8339548):
        raise ValueError("Unexpected 2801 program size")
    filters = np.frombuffer(program, np.uint8, offset=92)
    length = (179 + len(filters) + READ_WORDS + BLOCK_WORDS - 1) // BLOCK_WORDS * BLOCK_WORDS
    words = np.zeros(length, WORD)
    words[8:16] = 0x100
    words[80:168] = 0x500
    words[81] |= 2
    words[176:] = 0x300
    words[179 : 179 + len(filters)] |= filters
    for start in range(0, length, CHUNK_WORDS):
        yield words[start : start + CHUNK_WORDS]


def frame(program, pixels, first):
    """Send registers on the first frame. Then send 16x16 tiles of 14x14 BGR."""
    words = np.zeros(FRAME_WORDS[int(first)], WORD)
    offset = 344 if first else 0
    if first:
        words[8:96] = 0x500
        words[9] |= 4
        words[12:96] |= np.frombuffer(program, np.uint8, count=84, offset=8)
    words[offset + 8 : offset + 16] = 0x100
    words[offset + 256 : offset + 260] = 0x400
    words[offset + 256 : offset + 260] |= np.frombuffer(program, np.uint8, count=4, offset=4)
    words[offset + 300 :] = 0x300
    tiles = (
        np.frombuffer(planar224(pixels), np.uint8).reshape(3, 16, 14, 16, 14).transpose(1, 3, 0, 2, 4)
    )
    words[offset + 303 : offset + 303 + tiles.size].reshape(tiles.shape)[:] |= tiles
    return words


def decode(words, channels):
    if words.shape != (READ_WORDS,) or words.dtype != WORD or not 1 <= channels <= 512:
        raise ValueError("Expected 32768 little-endian words and 1..512 channels")
    # Bridge sets a status flag partway through the read. Only bits 3..7 carry data.
    if np.any((words & 0xFFFFF707) != 0x400):
        raise RuntimeError("2801 输出格式异常，请检查连接和设备状态")
    out = ((words >> 3) & 31).astype(np.uint8).reshape(512, 64)
    if out[channels:, :49].any() or out[:, 49:].any():
        raise RuntimeError("2801 输出填充区非零")
    return out[:channels, :49].reshape(channels, 7, 7).copy()

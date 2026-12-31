"""Text-free 7x7x512 GTICNN output, for custom heads and bit matching."""

import ctypes as C
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import spr2801 as spr
from .data import planar224


class Tensor(C.Structure):
    _fields_ = [(key, C.c_int) for key in ("width", "height", "depth", "stride")] + [
        ("buffer", C.c_void_p),
        ("customerBuffer", C.c_void_p),
        ("size", C.c_int),
        ("format", C.c_int),
        ("tag", C.c_void_p),
        ("next", C.c_void_p),
        ("callbackFn", C.c_void_p),
        ("privateData", C.c_void_p),
    ]


@contextmanager
def cnn(path, keep_polling=False, channels=32):
    with spr.device(keep_polling) as lib, spr.model(lib, Path(path)) as handle:
        lib.GtiEvaluate.argtypes = [C.c_void_p, C.POINTER(Tensor)]
        lib.GtiEvaluate.restype = C.POINTER(Tensor)

        def infer(x):
            buf = C.create_string_buffer(planar224(x))
            tensor = Tensor(224, 224, 3, 0, C.addressof(buf), None, 224 * 224 * 3)
            ptr = lib.GtiEvaluate(handle, C.byref(tensor))
            if not ptr or not ptr.contents.buffer:
                raise RuntimeError("GtiEvaluate 未返回特征")
            t = ptr.contents
            if (t.width, t.height, t.depth, t.size, t.format) != (7, 7, 512, 25088, 0):
                raise RuntimeError("预期 SDK 返回 7×7×512 uint8")
            raw = np.frombuffer(C.string_at(t.buffer, t.size), np.uint8).reshape(512, 7, 7)
            if raw[channels:].any():
                raise RuntimeError("填充通道异常，请检查模型与设备")
            return raw[:channels]

        yield infer

"""Linux eUSB inference on the verified SPR2801S revision, without GTI libraries."""

from contextlib import contextmanager
import ctypes as C
import fcntl
import os
from pathlib import Path
import stat
import struct
import time

import numpy as np

import spr2801 as spr
from .encoder import encode
from . import wire


class _Header(C.Structure):
    """Linux sg_io_hdr_t, v3 interface."""

    _fields_ = [
        ("interface_id", C.c_int),
        ("direction", C.c_int),
        ("command_length", C.c_ubyte),
        ("max_sense", C.c_ubyte),
        ("iov_count", C.c_ushort),
        ("length", C.c_uint),
        ("data", C.c_void_p),
        ("command", C.c_void_p),
        ("sense", C.c_void_p),
        ("timeout", C.c_uint),
        ("flags", C.c_uint),
        ("pack_id", C.c_int),
        ("user", C.c_void_p),
        ("status", C.c_ubyte),
        ("masked_status", C.c_ubyte),
        ("message", C.c_ubyte),
        ("sense_length", C.c_ubyte),
        ("host", C.c_ushort),
        ("driver", C.c_ushort),
        ("residual", C.c_int),
        ("duration", C.c_uint),
        ("info", C.c_uint),
    ]


def check_device(sg):
    """Fail closed on other bridges and disks, even with a matching VID/PID."""
    scsi = (sg / "device").resolve(strict=True)
    usb = next((p for p in scsi.parents if (p / "idVendor").is_file()), None)
    if usb is None:
        raise RuntimeError("缺少 USB 设备信息")
    for directory, expected in (
        (
            usb,
            {
                "idVendor": "05e3",
                "idProduct": "0769",
                "bcdDevice": "0017",
                "manufacturer": "Generic",
                "product": "USB3.0 Flash Disk",
                "serial": "000000000017",
            },
        ),
        (scsi, {"vendor": "Generic", "model": "MassStorageClass", "rev": "SR17", "type": "0"}),
    ):
        for field, value in expected.items():
            if (directory / field).read_text().strip() != value:
                raise RuntimeError(f"设备 {field} 与已验证的 SPR2801S SR17 不符，已拒绝访问")
    disks = list((scsi / "block").iterdir())
    if len(disks) != 1:
        raise RuntimeError("无法确认唯一的 eUSB 块设备")
    disk = disks[0]
    if (disk / "removable").read_text().strip() != "1" or (disk / "size").read_text().strip() not in (
        "0",
        "2097152",
    ):
        raise RuntimeError("介质属性与 SPR2801S 不符")
    dev = (disk / "dev").read_text().strip()
    udev = Path("/run/udev/data") / ("b" + dev)
    if udev.exists() and any(
        s.startswith(("E:ID_FS_", "E:ID_PART_TABLE_")) for s in udev.read_text().splitlines()
    ):
        raise RuntimeError("设备存在文件系统或分区表标记，已停止操作")
    spr.check_unused(sg)


@contextmanager
def _open(keep):
    sg, node, _ = spr.find_stick()
    with (sg / "dev").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_device(sg)
        identity = sg.resolve(strict=True)
        dev = os.makedev(*map(int, lock.read().strip().split(":")))
        with spr.pause_polling(sg, keep):
            fd = os.open(node, os.O_RDWR | os.O_NONBLOCK | os.O_EXCL | os.O_NOFOLLOW)
            try:
                st = os.fstat(fd)
                if (
                    not stat.S_ISCHR(st.st_mode)
                    or st.st_rdev != dev
                    or identity != sg.resolve(strict=True)
                ):
                    raise RuntimeError("sg 设备已发生变化")
                check_device(sg)
                yield fd
            finally:
                os.close(fd)


def _command(length, receive):
    """Only the bridge's fixed eUSB mailbox and known packet lengths."""
    valid = (
        (wire.READ_WORDS,)
        if receive
        else (wire.CHUNK_WORDS, *(n % wire.CHUNK_WORDS for n in wire.BOOT_WORDS), *wire.FRAME_WORDS)
    )
    if length not in valid:
        raise ValueError("Unsupported eUSB transfer size")
    return struct.pack(">BBIBHB", 0x28 if receive else 0x2A, 0, 0x2000, 0, length // wire.BLOCK_WORDS, 0)


def _transfer(fd, words, receive=False):
    if words.dtype != wire.WORD or words.ndim != 1 or not words.flags.c_contiguous:
        raise ValueError("Invalid eUSB buffer")
    command = C.create_string_buffer(_command(len(words), receive))
    sense = C.create_string_buffer(64)
    hdr = _Header(
        ord("S"),
        -3 if receive else -2,
        10,
        64,
        0,
        words.nbytes,
        words.ctypes.data,
        C.addressof(command),
        C.addressof(sense),
        7000,
    )
    fcntl.ioctl(fd, 0x2285, hdr, True)
    if hdr.status or hdr.host or hdr.driver or hdr.residual or hdr.info & 1:
        raise RuntimeError(
            f"SG_IO 失败 status={hdr.status} host={hdr.host} driver={hdr.driver} residual={hdr.residual} sense={sense.raw[: hdr.sense_length].hex()}"
        )


@contextmanager
def cnn(p, keep_polling=False):
    """Encode a validated local NPZ, load once, then accept planar uint8 images."""
    program = encode(p)
    channels = p["fc"].shape[1] // 49
    with _open(keep_polling) as fd:
        for packet in wire.upload(program):
            _transfer(fd, packet)
        first = True
        active = True

        def infer(pixels):
            nonlocal first, active
            if not active:
                raise RuntimeError("2801 会话已关闭")
            packet = wire.frame(program, pixels, first)
            result = np.empty(wire.READ_WORDS, dtype=wire.WORD)
            active = False
            _transfer(fd, packet)
            # The bridge may shift or truncate a read before convolution completes.
            time.sleep(0.012)
            _transfer(fd, result, receive=True)
            features = wire.decode(result, channels)
            first = False
            active = True
            return features

        try:
            yield infer
        finally:
            active = False

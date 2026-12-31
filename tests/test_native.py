import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from reborn import compiler, data, encoder, gallery, native, weights, wire

MNIST = data.ROOT / "examples/mnist/weights.npz"
RGB = data.ROOT / "examples/rgb/weights.npz"


class NativeTest(unittest.TestCase):
    def test_sdk_containers_without_mdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            compiler.build(MNIST, dest)
            for name, expected in (
                ("features.model", "62b06df584b3e96c6b860ce2635b38ac191eea77438c59b32299e42219c48357"),
                ("classifier.model", "7098c64a0d2a493b5e6877a174e9cd1c27b8af178eb381c65b7beff017e26b4e"),
            ):
                self.assertEqual(compiler.digest(dest / name), expected)

    def test_encoder_matches_reports(self):
        for model, digest in (
            (MNIST, "6846d6d4ee79bc216bf9dd87535b5be6c900edece84b943bd6a38f2de85ed076"),
            (RGB, "50eb578abb6e5e2d0a849e0c9410a21c0eacc5f13d469767dc08122183f9a0fc"),
        ):
            blob = encoder.encode(weights.load(model))
            self.assertEqual(hashlib.sha256(blob).hexdigest(), digest)

    def test_physical_protocol(self):
        blob = encoder.encode(weights.load(MNIST))
        digest = hashlib.sha256()
        lengths = []
        for packet in wire.upload(blob):
            lengths.append(packet.nbytes)
            digest.update(packet)
        self.assertEqual(lengths, [1048576] * 20 + [131584])
        self.assertEqual(
            digest.hexdigest(), "1b7b0a8201a497f03cf7361ef3c26721d897b95e1178838b8c4a551b874e7510"
        )
        pixels = np.arange(3 * 224 * 224).astype("u1").reshape(3, 224, 224)
        for first, expected in (
            (True, "2413d57f686c9f8f0cad472124d7c790bd2c8a5663c512e9f5e3ede68dc205a2"),
            (False, "31d8778b74e9b733f651bf3f26ba07479c86dd1967dadf564cdea83e3f12a52a"),
        ):
            frame = wire.frame(blob, pixels, first)
            self.assertEqual(hashlib.sha256(frame).hexdigest(), expected)
        self.assertEqual(native._command(32768, True).hex(), "28000000200000010000")
        for n in (0, -1, 128, 32768, 1234567):
            with self.assertRaises(ValueError):
                native._command(n, False)

    def test_bad_read_is_rejected(self):
        words = np.full(32768, 0xC00, wire.WORD)
        words[:30] = 0x400
        words[64] |= 31 << 3
        self.assertEqual(wire.decode(words, 2)[1, 0, 0], 31)
        for idx, corrupt in [(1, 1), (49, 8), (128, 8), (512, 0x1000), (900, 0x400)]:
            bad = words.copy()
            bad[idx] ^= corrupt
            with self.assertRaises(RuntimeError):
                wire.decode(bad, 2)

    def test_nonmatching_device_and_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            sg = Path(tmp) / "usb" / "sg0"
            scsi = sg / "device"
            disk = scsi / "block" / "sda"
            (disk / "holders").mkdir(parents=True)
            for directory, fields in (
                (
                    sg.parent,
                    dict(
                        idVendor="05e3",
                        idProduct="0769",
                        bcdDevice="0017",
                        manufacturer="Generic",
                        product="USB3.0 Flash Disk",
                        serial="000000000017",
                    ),
                ),
                (scsi, dict(vendor="Generic", model="MassStorageClass", rev="SR17", type="0")),
                (disk, dict(removable="1", size="2097152", dev="1234:5678")),
            ):
                for k, v in fields.items():
                    (directory / k).write_text(v)
            native.check_device(sg)
            for field in (
                scsi / "rev",
                disk / "size",
                disk / "removable",
                sg.parent / "serial",
                sg.parent / "idVendor",
            ):
                original = field.read_text()
                field.write_text("wrong")
                with self.assertRaises(RuntimeError):
                    native.check_device(sg)
                field.write_text(original)
            (disk / "sda1").mkdir()
            (disk / "sda1/partition").write_text("1")
            with self.assertRaises(RuntimeError):
                native.check_device(sg)

    def test_transfer_error_invalidates_session(self):
        def io(fd, words, receive=False):
            if receive:
                raise RuntimeError("bad read")

        x = np.zeros((1, 28, 28), np.uint8)
        with (
            mock.patch.object(native, "_open", return_value=nullcontext(0)),
            mock.patch.object(native, "_transfer", side_effect=io) as transfer,
        ):
            with native.cnn(weights.load(MNIST)) as infer:
                with self.assertRaisesRegex(RuntimeError, "bad read"):
                    infer(x)
                with self.assertRaisesRegex(RuntimeError, "会话已关闭"):
                    infer(x)
            with self.assertRaisesRegex(RuntimeError, "会话已关闭"):
                infer(x)
            self.assertEqual(transfer.call_count, 23)

    def test_wrong_index_rejected_before_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "index.npz"
            np.savez(db, source="wrong")
            with mock.patch.object(native, "_open") as device:
                with self.assertRaisesRegex(ValueError, "模型不同"):
                    gallery.search(db, [], 1, run=MNIST.parent)
                device.assert_not_called()


@unittest.skipUnless(os.getenv("SPR_TEST_NATIVE") == "1", "native USB opt-in")
class RealDeviceTest(unittest.TestCase):
    def test_no_sdk(self):
        import spr2801

        for model in (MNIST, RGB):
            p = weights.load(model)
            x = np.random.default_rng(901).integers(
                0, 256, (8, p["w1"].shape[1], 28, 28), dtype=np.uint8
            )
            with (
                mock.patch.object(spr2801, "load_sdk", side_effect=AssertionError),
                native.cnn(p) as infer,
            ):
                actual = np.stack([infer(item) for item in x])
            np.testing.assert_array_equal(actual, weights.reference(p, x))

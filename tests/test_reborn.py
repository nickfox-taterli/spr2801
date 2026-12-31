import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np

from reborn import compiler, data, weights
from reborn.inference import checked, probabilities
import spr2801

ROOT = data.ROOT
EXAMPLE = ROOT / "examples/mnist/weights.npz"


class ReferenceTest(unittest.TestCase):
    def test_class_centroids(self):
        from reborn.gallery import centroids

        a, b, c = np.eye(3, 512, dtype=np.float32)
        labels, features = centroids(["blue", "red", "blue"], [a, b, c])
        self.assertEqual(labels.tolist(), ["blue", "red"])
        np.testing.assert_allclose(features[0], (a + c) / np.sqrt(2))
        np.testing.assert_array_equal(features[1], b)
        with self.assertRaises(ValueError):
            centroids(["red"], [b])
        with self.assertRaises(ValueError):
            centroids(["blue", "blue", "red"], [a, -a, b])

    def test_cpu_without_sdk(self):
        p = weights.load(EXAMPLE)
        x = data.picture(ROOT / "examples/seven.png", 1)
        y = weights.reference(p, x[None])
        self.assertEqual(y.shape, (1, 32, 7, 7))
        self.assertLessEqual(int(y.max()), 31)
        pred = probabilities(weights.logits(p, y))[0]
        self.assertEqual(pred.argmax(), 7)
        self.assertGreater(pred[7], 0.95)

    def test_padded_layout(self):
        layers = list(compiler.stages(weights.load(EXAMPLE)))
        self.assertEqual(
            [block[0][0].shape[:2] for block in layers],
            [(64, 3), (128, 64), (128, 128), (128, 128), (512, 128)],
        )
        self.assertFalse(layers[-1][0][0][32:].any())
        self.assertFalse(layers[-2][0][0][:, 1:].any())
        self.assertEqual(layers[0][0][0][0, 0, 1, 1], 1)

    def test_invalid_weights_rejected(self):
        for key, value in (
            ("bits", np.array([2, 3])),
            ("shifts", np.array([1, 99])),
            ("labels", np.array(["same", "same"])),
            ("fc", np.zeros(3)),
        ):
            p = weights.load(EXAMPLE)
            p[key] = value
            with self.assertRaises(ValueError):
                weights.validate(p)
        p = weights.load(EXAMPLE)
        p["w1"][0, 0, 0, 0] = 0.1234
        with self.assertRaises(ValueError):
            weights.validate(p)

    def test_input_order(self):
        x = np.zeros((3, 28, 28), np.uint8)
        x[1, 1, 2] = 213
        y = np.frombuffer(data.planar224(x), np.uint8).reshape(3, 224, 224)
        self.assertTrue((y[1, 8:16, 16:24] == 213).all())
        self.assertEqual(y.sum(), 213 * 64)

    def test_restore_polling_after_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            sg = Path(tmp)
            f = sg / "device/block/sda/events_poll_msecs"
            f.parent.mkdir(parents=True)
            f.write_text("-1\n")
            with self.assertRaises(RuntimeError):
                with spr2801.pause_polling(sg, False):
                    self.assertTrue(f.read_text().startswith("0\n"))
                    raise RuntimeError
            self.assertEqual(f.read_text(), "-1\n")

    def test_check_mismatched_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text('{"weights.npz":"wrong"}')
            (root / "weights.npz").write_bytes(b"x")
            with self.assertRaises(ValueError):
                checked(root)

    def test_device_missing_does_not_use_cpu(self):
        with mock.patch.object(Path, "glob", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "05e3:0769"):
                spr2801.find_stick()


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class TrainTest(unittest.TestCase):
    def test_reference_agrees_with_torch(self):
        import torch
        from reborn.network import Tiny2801, round_away

        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.assertEqual(round_away(torch.tensor([-0.5, 0.5])).tolist(), [-1, 1])
        for masks in ((3, 3), (3, 1), (1, 3), (1, 1)):
            net = Tiny2801(3, 2, masks)
            x = torch.randint(0, 256, (2, 3, 28, 28), dtype=torch.uint8)
            with tempfile.TemporaryDirectory() as tmp:
                ck = Path(tmp) / "model.pt"
                out = Path(tmp) / "weights.npz"
                torch.save(
                    dict(
                        format="spr2801-tiny-v1",
                        channels=3,
                        state=net.state_dict(),
                        labels=["a", "b"],
                        bits=masks,
                        shifts=net.shifts,
                    ),
                    ck,
                )
                weights.export(ck, out)
                p = weights.load(out)
                ref = weights.reference(p, x.numpy())
                np.testing.assert_array_equal(ref, net.features(x).detach().numpy())
                np.testing.assert_allclose(weights.logits(p, ref), net(x).detach().numpy(), atol=1e-5)
                net(x).sum().backward()
                self.assertTrue(torch.isfinite(net.conv1.weight.grad).all())
                self.assertGreater(float(net.conv2.weight.grad.abs().sum()), 0)

    def test_unsupported_ops(self):
        from torch import nn
        from reborn.torch_export import parse

        for layer in (
            nn.SiLU(),
            nn.Conv2d(3, 8, 1),
            nn.Conv2d(3, 3, 3, padding=1, groups=3),
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
        ):
            with self.assertRaises(ValueError):
                parse(nn.Sequential(layer).eval())

    @unittest.skipUnless(find_spec("onnx"), "optional ONNX")
    def test_onnx_gemm_and_bn(self):
        import torch
        from torch import nn
        from reborn.onnx_import import read_graph

        net = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 49, 2),
        ).eval()
        x = torch.rand(1, 1, 28, 28)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            torch.onnx.export(net, x, path, opset_version=17, dynamo=False, do_constant_folding=False)
            clone, c, h = read_graph(path)
            self.assertEqual((c, h), (1, 28))
            torch.testing.assert_close(net(x), clone(x))


@unittest.skipUnless(os.environ.get("SPR_TEST_DEVICE") == "1", "real USB device opt-in")
class DeviceTest(unittest.TestCase):
    def test_compile_and_readback(self):
        from reborn.hardware import cnn

        with tempfile.TemporaryDirectory() as tmp:
            compiler.build(EXAMPLE, tmp)
            p = weights.load(EXAMPLE)
            x = np.random.default_rng(12).integers(0, 256, (8, 1, 28, 28), dtype=np.uint8)
            with cnn(Path(tmp) / "features.model") as infer:
                data_on_chip = np.stack([infer(im) for im in x])
            np.testing.assert_array_equal(data_on_chip, weights.reference(p, x))


if __name__ == "__main__":
    unittest.main()

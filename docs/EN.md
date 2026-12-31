# SPR2801 Reborn 0.2.0

[中文](../README.md) · [Device report](native-mnist.json) · [Model layouts](MODELS.md) · [Native implementation](NATIVE.md)

Train, compile and run small quantized CNN classifiers on a Lightspeeur 2801S eUSB stick. The default path needs no vendor SDK, MDK, firmware download or precompiled model. The repository includes a handwritten digit classifier, a synthetic RGB classifier and a test image.

## Run from a fresh clone

Use Linux and Python 3.11 or later. From the repository root, install NumPy and Pillow and try the CPU demo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m reborn predict examples/seven.png --run examples/mnist --backend cpu
```

**Verify the physical device is an accelerator before running inference. Never mount, partition or format it.** The eUSB protocol transports data via SCSI read/write commands. Using these commands on real storage can damage data. The native driver accepts one `05e3:0769` device matching the tested SR17 revision, USB descriptors including the serial field, and media checks. Other variants may be rejected. Only one physical stick was tested, on Debian 13 x86-64.

```bash
python -m reborn doctor
python -m reborn predict examples/seven.png --run examples/mnist
python -m examples.colors
python -m reborn eval --data runs/rgb --run examples/rgb --limit 0
```

Expect `7   97.60%   [native]` for the digit. No CPU fallback occurs. The process needs access to its SCSI generic character device. When permitted it temporarily pauses media polling for the stick. Use `--keep-polling` to keep current settings. The program never installs [udev rules](69-spr2801.rules) automatically.

The following commands perform nearest-centroid classification using the example RGB features. Omit `--classes` when indexing for image retrieval. Always specify the same weights with `--run` in both commands. Omitting `--run` here selects the optional legacy CDVA interface.

```bash
python -m reborn index runs/rgb/train --run examples/rgb --classes -o runs/colors.npz
python -m reborn search runs/colors.npz runs/rgb/test/green/1.png --run examples/rgb -k 2
```

## Train and compile

The following offline example uses the synthetic data created by `python -m examples.colors`. Install the optional training dependency first.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m reborn train --data runs/rgb --color --bits 31 --epochs 8 --run runs/new
python -m reborn eval --data runs/rgb --run runs/new --limit 0
python -m reborn build runs/new/weights.npz --run runs/new
```

For custom images replace `runs/rgb` with a directory containing `train/<class>/` and `test/<class>/` subdirectories. The host runs quantization-aware training. Native inference encodes weights directly in memory. The optional build step exports compatible files. The stick runs convolution and pooling, while the host handles the linear classifier and softmax.

The PyTorch Sequential exporter and optional single-file ONNX importer support dense 3 × 3 stride-one convolutions with padding 1, optional folded batch normalization, ReLU, 2 × 2 max pooling, flatten and one linear classifier. Block depths are 1/1 for 28 × 28 input and 1/1/1/1/1 or 2/2/3/3/3 for 224 × 224 input. See [RGB examples](../examples/export_rgb.py). Check accuracy on held-out images after quantization.

## Reproduce and share

`python -m reborn eval --run examples/mnist --limit 0` downloads and verifies the [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) test set. Native inference classified 9,886 of 10,000 digits correctly. All 15,680,000 active features matched the quantized CPU implementation. Average call time was 23.29 ms including input expansion, waiting, transfer and decoding, excluding model loading and classification.

Use `python -m unittest discover -s tests -v` for offline checks. Set `SPR_TEST_NATIVE=1` to add physical device tests. Run `python tools/release.py` to generate a ZIP archive and checksum from an explicit list of files. Original code and examples are available under [0BSD](../LICENSE). Any separately obtained legacy runtime, model or compiler remains subject to its own terms.

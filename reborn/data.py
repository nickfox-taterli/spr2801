"""28x28 image input, stored as planar uint8. Color mode uses BGR order."""

import gzip
import hashlib
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/mnist"
# IDX archives from the torchvision MNIST mirrors.
DIGESTS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def idx(name, offset):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True, parents=True)
        for base in (
            "https://ossci-datasets.s3.amazonaws.com/mnist/",
            "https://storage.googleapis.com/cvdf-datasets/mnist/",
        ):
            try:
                with urllib.request.urlopen(base + name, timeout=60) as response:
                    buf = response.read(12_000_000)
                if hashlib.sha256(buf).hexdigest() != DIGESTS[name]:
                    raise ValueError("invalid MNIST digest")
                with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
                    f.write(buf)
                Path(f.name).replace(path)
                break
            except (OSError, ValueError) as exc:
                error = exc
        else:
            raise OSError(f"MNIST 下载失败 {name}: {error}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"MNIST 校验失败，请移走损坏的文件 {path}")
    return np.frombuffer(gzip.decompress(raw), dtype=np.uint8, offset=offset).copy()


def picture(path, channels, invert=False, size=28):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("L" if channels == 1 else "RGB")
        x = np.asarray(img.resize((size, size), Image.Resampling.BILINEAR))
    x = x[None] if channels == 1 else x.transpose(2, 0, 1)[::-1]
    return np.ascontiguousarray(255 - x if invert else x)


def dataset(source, split, limit=0, channels=1, size=28):
    if str(source) == "mnist":
        if channels != 1 or size != 28:
            raise ValueError("MNIST 需要 28x28 单通道模型")
        key = "train" if split == "train" else "t10k"
        x = idx(f"{key}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28)
        y = idx(f"{key}-labels-idx1-ubyte.gz", 8)
        n = limit or len(y)
        return x[:n], y[:n].astype(np.int64), list("0123456789")
    root = Path(source) / split
    labels = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if len(labels) < 2:
        raise ValueError(f"{root} 下至少需要两个类别目录")
    items = []
    for i, name in enumerate(labels):
        paths = [
            p
            for p in sorted((root / name).iterdir())
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        ]
        if not paths:
            raise ValueError(f"类别 {name} 没有图片")
        items.extend((p, i) for p in paths)
    np.random.default_rng(2801).shuffle(items)
    items = items[: limit or len(items)]
    return (
        np.stack([picture(p, channels, size=size) for p, _ in items]),
        np.array([y for _, y in items], dtype=np.int64),
        labels,
    )


def planar224(x):
    if x.shape[0] == 1:
        x = x.repeat(3, axis=0)
    if x.shape == (3, 224, 224) and x.dtype == np.uint8:
        return x.tobytes()
    if x.shape != (3, 28, 28) or x.dtype != np.uint8:
        raise ValueError("Expected CHW uint8 input")
    return x.repeat(8, axis=1).repeat(8, axis=2).tobytes()

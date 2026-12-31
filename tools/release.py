"""Build the public archive from an explicit list. No SDK or user data required."""

import hashlib
from pathlib import Path
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "spr2801-reborn-0.2.0"
FILES = """
.gitignore
.gitattributes
LICENSE
README.md
requirements.txt
spr2801.py
reborn/__init__.py
reborn/__main__.py
reborn/compiler.py
reborn/data.py
reborn/encoder.py
reborn/gallery.py
reborn/hardware.py
reborn/inference.py
reborn/native.py
reborn/network.py
reborn/onnx_import.py
reborn/torch_export.py
reborn/weights.py
reborn/wire.py
examples/__init__.py
examples/colors.py
examples/export_rgb.py
docs/69-spr2801.rules
docs/EN.md
docs/MODELS.md
docs/NATIVE.md
docs/native-mnist.json
docs/native-compat.json
docs/mnist-10000.json
docs/mnist-training.txt
docs/mixed.json
docs/onnx.json
docs/rgb.json
docs/vgg.json
tests/test_reborn.py
tests/test_native.py
tools/release.py
""".split()
ASSETS = {
    "examples/rgb/weights.npz": "c5c26c07bf5ae587102c771ea89891ec71a8d7cb9c3c71fa0bf934893ae6b0e3",
    "examples/mnist/weights.npz": "061188c56ed15464196a22bfe7a87a3a2156edd75d5b14dc351fff6106b08261",
    "examples/seven.png": "91bd1f155166c1cf1da9e113d1232ac2ea65e98f8c8ac2fb068b386303d65e70",
}


def contents(name):
    path = ROOT / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Refusing a link or special file: {name}")
    raw = path.read_bytes()
    if name in ASSETS:
        if hashlib.sha256(raw).hexdigest() != ASSETS[name]:
            raise ValueError(f"Unexpected sample data: {name}")
    elif b"\0" in raw or len(raw) > 256 * 1024:
        raise ValueError(f"Unexpected binary or oversized file: {name}")
    else:
        raw.decode("utf-8")
    return raw


def main():
    dist = ROOT / "dist"
    if dist.is_symlink():
        raise ValueError("dist must be a local directory")
    dist.mkdir(exist_ok=True)
    names = sorted([*FILES, *ASSETS])
    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        package = Path(tmp) / f"{NAME}.zip"
        with zipfile.ZipFile(package, "w") as archive:
            for name in names:
                item = zipfile.ZipInfo(f"{NAME}/{name}", (2026, 1, 1, 0, 0, 0))
                item.create_system = 3
                mode = 0o755 if name == "spr2801.py" else 0o644
                item.external_attr = (stat.S_IFREG | mode) << 16
                archive.writestr(
                    item, contents(name), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
        with zipfile.ZipFile(package) as archive:
            if archive.testzip() is not None:
                raise ValueError("Failed archive verification")
        sha = hashlib.sha256(package.read_bytes()).hexdigest()
        checksum = package.with_suffix(".zip.sha256")
        checksum.write_text(f"{sha}  {package.name}\n")
        package.replace(dist / package.name)
        checksum.replace(dist / checksum.name)
    print(f"{len(names)} files, {sha}  dist/{package.name}")


if __name__ == "__main__":
    main()

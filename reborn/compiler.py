"""Build 2801 chip data and SDK 5 containers, with an optional legacy MDK reference."""

import ctypes as C
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from .data import ROOT
from .weights import layout, load

MDK = Path(os.environ.get("SPR2801_MDK", ROOT / "local/mdk")).resolve()
CONFIG = MDK / "gti/config/libgticonfig2801.so"
PACKER = MDK / "gti/chip/libmodeltools.so"


def stages(p):
    blocks, widths = layout(p)
    inc = 3
    if len(blocks) == 2:
        # Route up to three channels through centered unit taps. The physical widths
        # are significant even when most filters are zero.
        for out in (64, 128, 128):
            w = np.zeros((out, inc, 3, 3), np.float32)
            for k in range(p["w1"].shape[1]):
                w[k, k, 1, 1] = 1
            yield [(w, np.zeros(out, np.float32), 3, 8)]
            inc = out
    i = 0
    for count, out in zip(blocks, widths):
        block = []
        for _ in range(count):
            i += 1
            w = np.zeros((out, inc, 3, 3), np.float32)
            b = np.zeros(out, np.float32)
            src = p[f"w{i}"]
            w[: len(src), : src.shape[1]] = src
            b[: len(src)] = p[f"b{i}"]
            block.append((w, b, int(p["bits"][i - 1]), int(p["shifts"][i - 1])))
            inc = out
        yield block


def write_inputs(p, legacy=True):
    desc = {"model": [{"ChipType": 2801, "MajorLayerNumber": 5}], "layer": []}
    with ExitStack() as stack:
        if legacy:
            weights = stack.enter_context(open("w.txt", "w"))
            biases = stack.enter_context(open("b.txt", "w"))
        for i, block in enumerate(stages(p)):
            w, _, bits, _ = block[0]
            desc["layer"].append(
                dict(
                    major_layer=i + 1,
                    image_size=224 >> i,
                    input_channels=w.shape[1],
                    output_channels=w.shape[0],
                    pooling=True,
                    sublayer_number=len(block),
                    coef_bits=bits,
                    scaling=[item[3] for item in block],
                )
            )
            if not legacy:
                continue
            for w, b, _, _ in block:
                for a, stream in ((w, weights), (b, biases)):
                    # Avoid formatting the inactive hardware channels one by one.
                    nonzero = np.flatnonzero(a)
                    end = int(nonzero[-1]) + 1 if len(nonzero) else 0
                    np.savetxt(stream, a.ravel()[:end], fmt="%.12g")
                    stream.write("0\n" * (a.size - end))
    Path("net.json").write_text(json.dumps(desc, indent=2))


def layer(op, name, channels, size=1, file=None, **fields):
    return {
        "operation": op,
        "name": name,
        "output channels": channels,
        "output height": size,
        "output width": size,
        "data offset": 0 if file else None,
        "data file": file,
        **fields,
    }


def compose(packer, name, layers):
    src = Path(name + ".json")
    description = json.dumps(dict(name="tiny2801", version=100, layer=layers), indent=2).encode()
    dest = Path(name + ".model")
    if packer is None:
        # Reserve the formatted description plus room for each layer's data offsets.
        # SDK 5 uses byte offsets from the beginning of the container.
        header = json.loads(description)
        offset = reserve = len(description) + 128 * len(layers)
        payloads = []
        for item in header["layer"]:
            if item["data file"]:
                path = Path(item.pop("data file"))
                payloads.append(path)
                size = path.stat().st_size
                item["data offset"], item["data size"] = offset, size
                offset += size
        text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        if len(text) >= reserve:
            raise ValueError("SDK container header overflow")
        with dest.open("wb") as f:
            f.write(text.ljust(reserve, b"\0"))
            for path in payloads:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, f)
    else:
        src.write_bytes(description)
        if packer.GtiComposeModelFile(bytes(src), bytes(dest)) != 0:
            raise RuntimeError(f"无法封装 {name}")
    raw = dest.read_bytes()
    header = json.JSONDecoder().raw_decode(raw[:16384].decode("latin1"))[0]
    for spec, original in zip(header["layer"], layers, strict=True):
        if original["data file"]:
            start, length = spec["data offset"], spec["data size"]
            if not length or raw[start : start + length] != Path(original["data file"]).read_bytes():
                raise ValueError(f"{spec['name']} 打包校验失败")


def _legacy_compiler():
    cfg = C.CDLL(str(CONFIG))
    cfg.GtiConvertInternalToSDK.argtypes = [C.c_char_p] * 7 + [C.c_bool]
    cfg.GtiConvertInternalToSDK(
        b"net.json", b"w.txt", b"b.txt", b"GTI2801", b"chip.dat", b"chip.tb", b".", False
    )
    if Path("chip.dat").stat().st_size < 1024:
        raise ValueError("编译器未生成有效的 DAT")
    packer = C.CDLL(str(PACKER))
    packer.GtiComposeModelFile.argtypes = [C.c_char_p, C.c_char_p]
    return packer


def worker(legacy=False):
    # Run in a scratch directory and process, away from the SDK runtime and user files.
    p = load("weights.npz")
    write_inputs(p, legacy)
    packer = None
    if legacy:
        packer = _legacy_compiler()
    else:
        from .encoder import encode

        Path("chip.dat").write_bytes(encode(p))
        print("SPR2801 Reborn native encoder and SDK 5 container writer")
    # 512 is the physical output width in channels. Inactive outputs are zero-padded.
    cnn = layer(
        "GTICNN",
        "cnn",
        512,
        7,
        "chip.dat",
        mode=0,
        device={"chip": "2801", "type": 0, "emmc delay": 12000, "name": None},
        inputs=[dict(format="byte", prefilter="interlace_tile_encode", shape=[224, 224, 3])],
        outputs=[
            {
                "format": "byte",
                "postfilter": "fc77_decode",
                "layer scaledown": 3,
                "shape": [7, 7, 512, 49, 32768],
            }
        ],
        **{"output scaledown": 3},
    )
    compose(packer, "features", [cnn])
    n = len(p["labels"])
    # The SDK FC binary stores (in, out) followed by row-major OI float32 weights and biases.
    fc = np.zeros((n, 512 * 49), dtype="<f4")
    fc[:, : p["fc"].shape[1]] = p["fc"] / 31
    with open("fc.bin", "wb") as f:
        f.write(struct.pack("<ii", 512 * 49, n))
        fc.tofile(f)
        p["bias"].astype("<f4").tofile(f)
    Path("labels.txt").write_text("".join(f"{i} class_{i}\n" for i in range(n)))
    image = layer(
        "IMAGEREADER",
        "image reader",
        3,
        224,
        **{"input format": "CS_BGR24_PLANAR", "output format": "CS_BGR24_PLANAR"},
    )
    compose(
        packer,
        "classifier",
        [
            image,
            cnn,
            layer("FC", "fc", n, file="fc.bin", relu=0),
            layer("SOFTMAX", "softmax", n),
            layer("LABEL", "label", min(n, 5), file="labels.txt"),
        ],
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(weights, run, legacy=False):
    run = Path(run)
    run.mkdir(exist_ok=True, parents=True)
    load(weights)
    for so in (CONFIG, PACKER) if legacy else ():
        if not so.is_file():
            raise FileNotFoundError(f"缺少 {so}，请设置 SPR2801_MDK 或去掉 --mdk")
    with tempfile.TemporaryDirectory(prefix="spr-build-") as tmp:
        tmp = Path(tmp)
        shutil.copyfile(weights, tmp / "weights.npz")
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-m", "reborn.compiler", *(["--mdk"] if legacy else [])],
            env=env,
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        (run / "compiler.log").write_bytes(proc.stdout)
        if proc.returncode or not (tmp / "classifier.model").is_file():
            raise RuntimeError(f"转换失败，详见 {run / 'compiler.log'}")
        manifest = {}
        for f in ("features.model", "classifier.model", "weights.npz", "net.json", "chip.dat"):
            manifest[f] = digest(tmp / f)
            shutil.copyfile(tmp / f, run / f)
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"已生成 {run}/features.model 和 {run}/classifier.model")


if __name__ == "__main__":
    worker(legacy="--mdk" in sys.argv)

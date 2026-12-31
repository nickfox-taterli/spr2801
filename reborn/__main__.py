"""Command line for SPR2801 Reborn."""

import argparse
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import zipfile
import tarfile

from importlib.util import find_spec

DEFAULT = Path("runs/mnist")


def number(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("应为正整数")
    return value


def doctor(runtime_only=False, sdk=False):
    print(f"{platform.system()} {platform.machine()} | Python {platform.python_version()}")

    for module in ("numpy", "PIL", "torch"):
        print(
            module,
            "OK" if find_spec(module) else "未安装",
            "（仅训练、导出需要）" if module == "torch" else "",
        )
    import spr2801 as spr

    if sdk or runtime_only:
        from .compiler import CONFIG, PACKER

        libs = [spr.LIB / "libGTILibrary.so"]
        if sdk:
            libs.extend((CONFIG, PACKER))
        for path in libs:
            if not path.is_file():
                raise FileNotFoundError(f"缺少可选库 {path}")
            # Avoid mixing different runtime versions in the same process.
            result = subprocess.run(
                [sys.executable, "-I", "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])", str(path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode:
                error = result.stderr.strip().splitlines()
                raise RuntimeError(f"{path.name} 加载失败 {error[-1] if error else result.returncode}")
        print("可选动态库加载通过")
    try:
        sg, node, speed = spr.find_stick()
        if sdk or runtime_only:
            spr.check_unused(sg)
        else:
            from .native import check_device

            check_device(sg)
            print("原生 eUSB 路径，SR17 描述符匹配，无需 SDK/MDK")
        access = os.access(node, os.R_OK | os.W_OK)
        print(f"05e3:0769  {node}  USB {speed} Mb/s  {'可读写' if access else '缺少读写权限'}")
    except (OSError, RuntimeError) as exc:
        print(exc)
        access = False
    if not access or not find_spec("numpy") or not find_spec("PIL"):
        sys.exit(1)


def capture_native_logs():
    # SDK printf goes to fd 1. Python result lines use the original stdout instead.
    sys.stdout.flush()
    sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)


def main():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(prog="python3 -m reborn", description="SPR2801 Reborn")
    sub = parser.add_subparsers(dest="command", required=True)
    diag = sub.add_parser("doctor", help="检查原生运行环境、设备和权限").add_mutually_exclusive_group()
    diag.add_argument("--sdk", action="store_true", help="检查厂商 SDK 和 MDK")
    diag.add_argument("--runtime-only", action="store_true", help="检查厂商推理 SDK")
    if find_spec("reborn.vendor") is not None:
        imp = sub.add_parser("import-sdk", help="从本地 ZIP、两个 TGZ 或解压目录导入厂商依赖")
        imp.add_argument("--runtime-only", action="store_true", help="只导入推理 SDK，无需 MDK")
        imp.add_argument("sources", type=Path, nargs="+")
    train = sub.add_parser("train", help="从 MNIST 或自定义目录做 PyTorch 量化感知训练")
    train.add_argument("--epochs", type=number, default=5)
    train.add_argument("--threads", type=number, default=3)
    train.add_argument("--seed", type=int, default=2801)
    train.add_argument("--color", action="store_true", help="使用 BGR 三通道")
    train.add_argument("--bits", choices=["33", "31", "13", "11"], default="33")
    export = sub.add_parser("export", help="从 checkpoint.pt 导出看得懂的 NPZ 量化权重")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("-o", "--output", type=Path, required=True)
    onnx = sub.add_parser("onnx", help="校准并转换受支持的 ONNX 顺序分类器")
    onnx.add_argument("model", type=Path)
    onnx.add_argument("--calibration", type=Path, required=True)
    onnx.add_argument("--labels", type=Path)
    onnx.add_argument("--bgr", action="store_true", help="原模型按 BGR 接收输入，默认 RGB")
    onnx.add_argument("-o", "--output", type=Path, required=True)
    encode = sub.add_parser("encode", help="离线生成 2801 芯片数据，无需 SDK 和 MDK")
    encode.add_argument("weights", type=Path)
    encode.add_argument("-o", "--output", type=Path, required=True)
    build = sub.add_parser("build", help="独立生成芯片数据和 SDK 兼容模型")
    build.add_argument("weights", type=Path)
    build.add_argument("--mdk", action="store_true", help="显式使用旧版厂商编译器进行对照")
    check = sub.add_parser("eval", help="测试准确率，对比 CPU 与实机")
    check.add_argument(
        "--backend",
        choices=("cpu", "native", "native-compare", "chip", "compare"),
        default="native-compare",
        help="默认原生实机与 CPU 比对。chip 和 compare 需厂商 SDK",
    )
    check.add_argument("--report", type=Path)
    predict = sub.add_parser("predict", help="分类图片，默认使用原生 USB 驱动")
    predict.add_argument("images", type=Path, nargs="+")
    predict.add_argument(
        "--backend",
        choices=("cpu", "native", "chip"),
        default="native",
        help="native 直连棒子，chip 使用厂商 SDK",
    )
    predict.add_argument("--invert", action="store_true", help="反色，适用于白底黑字")
    predict.add_argument("--json", action="store_true")
    index = sub.add_parser("index", help="用原生模型或 CDVA 给本地图片建索引")
    index.add_argument("folder", type=Path)
    index.add_argument("--classes", action="store_true", help="按一级子目录取平均特征，用于少样本分类")
    index.add_argument("-o", "--output", type=Path, required=True)
    search = sub.add_parser("search", help="在图片索引中查找相似图片或类别")
    search.add_argument("db", type=Path)
    search.add_argument("images", type=Path, nargs="+")
    search.add_argument("-k", type=number, default=5)
    inspect = sub.add_parser("inspect", help="离线读取 SDK 模型结构，不执行模型")
    inspect.add_argument("model", type=Path)
    for p in (train, build):
        p.add_argument("--run", type=Path, default=DEFAULT)
    for p in (check, predict):
        p.add_argument(
            "--run",
            type=Path,
            help="含 weights.npz 的目录，默认 runs/mnist，不存在时使用 examples/mnist",
        )
    for p in (train, check):
        p.add_argument("--data", default="mnist", help="mnist 或含 train/test 的目录")
        p.add_argument(
            "--limit", type=int, default=0 if p is train else 100, help="样本数量，0 使用全部"
        )
    for p in (predict, check, index, search):
        p.add_argument("--keep-polling", action="store_true")
    for p in (index, search):
        p.add_argument("--run", type=Path, help="使用此目录的权重直连棒子，省略时使用厂商 CDVA")
    args = parser.parse_args()
    if getattr(args, "limit", 0) < 0:
        parser.error("--limit 不可为负")
    if args.command == "doctor":
        return doctor(args.runtime_only, args.sdk)
    if args.command == "encode":
        from .encoder import encode as encode_weights
        from .weights import load
        import hashlib

        if args.output.resolve() == args.weights.resolve():
            raise ValueError("输出不能覆盖输入权重")
        program = encode_weights(load(args.weights))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(program)
        print(f"{hashlib.sha256(program).hexdigest()}  {args.output}")
        return
    if args.command == "import-sdk":
        from . import vendor

        return vendor.install(args.sources, runtime_only=args.runtime_only)
    if args.command in ("index", "search"):
        from . import gallery

        if args.run is None:
            capture_native_logs()
        if args.command == "index":
            return gallery.index(args.folder, args.output, args.keep_polling, args.classes, args.run)
        return gallery.search(args.db, args.images, args.k, args.keep_polling, args.run)
    if args.command == "inspect":
        with args.model.open("rb") as f:
            meta = json.JSONDecoder().raw_decode(f.read(1024 * 1024).decode("utf8", "replace"))[0]
        if not isinstance(meta, dict) or "layer" not in meta:
            raise ValueError("无法识别的模型文件")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return
    if args.command == "train":
        from .network import train
        from .weights import export

        train(
            args.data,
            args.run,
            args.epochs,
            args.limit,
            3 if args.color else 1,
            tuple(map(int, args.bits)),
            args.threads,
            args.seed,
        )
        export(args.run / "checkpoint.pt", args.run / "weights.npz")
    elif args.command == "export":
        from .weights import export

        export(args.checkpoint, args.output)
    elif args.command == "onnx":
        from .onnx_import import convert

        convert(args.model, args.calibration, args.output, args.labels, args.bgr)
    elif args.command == "build":
        from .compiler import build

        build(args.weights, args.run, args.mdk)
    else:
        if args.backend in ("chip", "compare"):
            capture_native_logs()
        if args.run is None:
            args.run = (
                DEFAULT
                if DEFAULT.exists() or args.backend in ("chip", "compare")
                else Path("examples/mnist")
            )
        from .inference import evaluate, predict

        if args.command == "eval":
            evaluate(args.run, args.data, args.limit, args.backend, args.report, args.keep_polling)
        else:
            predict(args.run, args.images, args.backend, args.invert, args.keep_polling, args.json)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except BlockingIOError:
        sys.exit("加速棒正忙，请等待其他任务结束")
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        ImportError,
        zipfile.BadZipFile,
        tarfile.TarError,
        subprocess.SubprocessError,
    ) as error:
        sys.exit(f"错误：{error}")

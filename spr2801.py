#!/usr/bin/env python3
"""Optional SDK compatibility commands for locally supplied models."""

import argparse
import ctypes as C
import fcntl
import json
import math
import os
import re
import signal
import statistics
import sys
import time
from contextlib import chdir, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIB = Path(os.environ.get("SPR2801_SDK_LIB", ROOT / "local/sdk-lib")).resolve()
BRIDGE = ROOT / "samples/scene/bridges.jpg"
CAR = ROOT / "samples/scene/car.jpg"
DEFAULTS = {"scene": [BRIDGE], "dog": [ROOT / "samples/dog/Samoyed.jpg"], "cdva": [BRIDGE, CAR]}


def find_stick():
    matches = []
    for sg in Path("/sys/class/scsi_generic").glob("sg[0-9]*"):
        for usb in (sg / "device").resolve().parents:
            if (usb / "idVendor").exists():
                if (usb / "idVendor").read_text().strip() == "05e3" and (
                    usb / "idProduct"
                ).read_text().strip() == "0769":
                    matches.append((sg, usb))
                break
    if len(matches) != 1:
        raise RuntimeError(
            f"找到 {len(matches)} 个 05e3:0769 sg 接口，需要一个。请检查 lsusb 和 sg 驱动。"
        )
    sg, usb = matches[0]
    node = Path("/dev") / sg.name
    major, minor = map(int, (sg / "dev").read_text().split(":"))
    if not node.is_char_device() or node.stat().st_rdev != os.makedev(major, minor):
        raise RuntimeError(f"找不到对应的 {node} 字符设备")
    return sg, node, (usb / "speed").read_text().strip()


def check_unused(sg):
    # Never compete with a mounted filesystem or a partitioned disk for this interface.
    mounted = {line.split()[2] for line in Path("/proc/self/mountinfo").read_text().splitlines()}
    for disk in (sg / "device/block").glob("*"):
        if (
            (disk / "dev").read_text().strip() in mounted
            or any(disk.glob("*/partition"))
            or any((disk / "holders").iterdir())
        ):
            raise RuntimeError(f"{disk.name} 有分区或正被使用，已停止操作")


@contextmanager
def pause_polling(sg, keep):
    # The Linux sd driver probes the stick for media, competing with the SDK's SG_IO.
    paths = list((sg / "device/block").glob("*/events_poll_msecs"))
    if keep or len(paths) != 1 or not os.access(paths[0], os.W_OK):
        yield
        return
    with paths[0].open("r+") as control:
        original = control.read().strip()
        try:
            control.seek(0)
            control.write("0\n")
            control.flush()
            yield
        finally:
            control.seek(0)
            control.write(original + "\n")
            control.flush()


def load_sdk():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    lib = C.CDLL(str(LIB / "libGTILibrary.so"), mode=C.RTLD_GLOBAL)
    lib.GtiCreateModel.argtypes = [C.c_char_p]
    lib.GtiCreateModel.restype = C.c_void_p
    lib.GtiDestroyModel.argtypes = [C.c_void_p]
    lib.GtiDestroyModel.restype = C.c_int
    lib.GtiImageEvaluate.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_int]
    lib.GtiImageEvaluate.restype = C.c_char_p
    return lib


@contextmanager
def model(lib, name):
    path = name.resolve() if isinstance(name, Path) else ROOT / "models" / f"{name}.model"
    if not path.is_file():
        raise FileNotFoundError(path)
    # GTI loads layer plugins relative to the working directory during model creation.
    with chdir(LIB):
        handle = lib.GtiCreateModel(bytes(path))
    if not handle:
        raise RuntimeError(f"加载 {name} 失败，请检查设备是否被占用")
    try:
        yield handle
    finally:
        lib.GtiDestroyModel(handle)


@contextmanager
def device(keep_polling=False):
    sg, node, _ = find_stick()
    if not os.access(node, os.R_OK | os.W_OK):
        raise PermissionError(f"需要 {node} 读写权限")
    with (sg / "dev").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_unused(sg)
        lib = load_sdk()
        with pause_polling(sg, keep_polling):
            yield lib


def prepare(path):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        r, g, b = rgb.resize((224, 224), Image.Resampling.BILINEAR).split()
        return b.tobytes() + g.tobytes() + r.tobytes()


def evaluate(lib, handle, pixels):
    start = time.perf_counter_ns()
    raw = lib.GtiImageEvaluate(handle, pixels, 224, 224, 3)
    ms = (time.perf_counter_ns() - start) / 1e6
    if not raw:
        raise RuntimeError("SDK 无返回值，请检查设备连接和内核日志")
    result = json.loads(raw)["result"]
    if not result:
        raise RuntimeError("SDK 返回空结果")
    return result, ms


def label(result):
    return re.sub(r"^\d+ (?:n\d+-)?", "", result[0]["label"])


def vector(result):
    v = result[0]
    if len(v) != 512 or not math.isclose(math.hypot(*v), 1.0, abs_tol=1e-4):
        raise ValueError("CDVA 特征长度或范数异常")
    return v


def cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


def classify(lib, key, files, as_json=False, check=False):
    aliases = {"bridges": "bridge", "car": "cars", "pet": "pets", "maltese": "maltese_dog"}
    reference = None
    matched = 0
    with model(lib, key) as handle:
        for path in files:
            result, ms = evaluate(lib, handle, prepare(path))
            if key == "cdva":
                v = vector(result)
                if reference is None:
                    reference = v
                score = cosine(reference, v)
                text = f"512 维，和首图的余弦相似度 {score:.6f}"
            else:
                top = label(result)
                text = f"{top:<20} {result[0]['probability']:9.4%}"
                if check:
                    expected = aliases.get(path.stem.lower(), path.stem.lower())
                    if top.lower() == expected:
                        matched += 1
                    else:
                        text += f" 预期 {expected}"
            if as_json:
                print(
                    json.dumps(
                        dict(file=str(path), model=key, ms=ms, result=result),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )
            else:
                print(f"{path.name:<24} {ms:7.2f} ms  {text}")
    if check:
        print(f"{key} 样图匹配 {matched}/{len(files)}")
        if not files or matched != len(files):
            raise RuntimeError("样图测试未通过")


def selftest(lib):
    for key in ("scene", "dog"):
        classify(lib, key, sorted((ROOT / "samples" / key).glob("*.jpg")), check=True)
    with model(lib, "cdva") as handle:
        a, b, a2 = [vector(evaluate(lib, handle, prepare(p))[0]) for p in (BRIDGE, CAR, BRIDGE)]
        same, other = cosine(a, a2), cosine(a, b)
        print(f"CDVA 512 维，桥与桥 {same:.6f}，桥与车 {other:.6f}")
        if same < 0.9999 or other >= same - 0.001:
            raise RuntimeError("CDVA 重复性或区分测试未通过")
    print("三项测试通过")


def benchmark(lib, count):
    print(f"每个模型预热 3 次，计时 {count} 次，仅统计 GtiImageEvaluate 调用")
    for key, files in DEFAULTS.items():
        pixels = prepare(files[0])
        with model(lib, key) as handle:
            times = []
            for i in range(count + 3):
                result, ms = evaluate(lib, handle, pixels)
                if key == "cdva":
                    vector(result)
                elif label(result) != {"scene": "bridge", "dog": "Samoyed"}[key]:
                    raise RuntimeError(f"{key} 结果异常，迭代 {i + 1}")
                if i >= 3:
                    times.append(ms)
            mean = statistics.mean(times)
            p95 = sorted(times)[math.ceil(0.95 * count) - 1]
            print(f"{key:<6} 平均 {mean:6.2f} ms   P95 {p95:6.2f} ms   {1000 / mean:5.2f} 次/秒")


def main():
    parser = argparse.ArgumentParser(description="SPR2801S USB 推理。默认用厂商样图自检。")
    parser.add_argument(
        "action",
        nargs="?",
        default="test",
        choices=["info", "test", "bench", *DEFAULTS],
        help="info 设备信息，test 自检，bench 测速，scene 场景，dog 犬种，cdva 图像特征",
    )
    parser.add_argument("images", nargs="*", type=Path, help="图片路径，可传多张")
    parser.add_argument("-n", type=int, help="bench 每个模型的计时次数，默认 50")
    parser.add_argument("--json", action="store_true", help="按行输出 JSON，包含完整分类或特征向量")
    parser.add_argument("--keep-polling", action="store_true", help="保留系统原有的磁盘轮询")
    args = parser.parse_intermixed_args()
    if args.action not in DEFAULTS and (args.images or args.json):
        parser.error("仅 scene、dog、cdva 接受图片或 --json")
    if args.n is not None and (args.n < 1 or args.action != "bench"):
        parser.error("-n 仅用于 bench，必须是正整数")
    for path in args.images:
        if not path.is_file():
            parser.error(f"找不到图片文件 {path}")
    sg, node, speed = find_stick()
    if args.action == "info":
        access = "可读写" if os.access(node, os.R_OK | os.W_OK) else "缺少读写权限"
        print(f"05e3:0769  {node}  USB {speed} Mb/s  {access}")
        return
    if not os.access(node, os.R_OK | os.W_OK):
        raise PermissionError(f"需要 {node} 读写权限")
    # Keep the vendor's C printf messages off the result stream.
    sys.stdout.flush()
    sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    with device(args.keep_polling) as lib:
        if args.action == "test":
            selftest(lib)
        elif args.action == "bench":
            benchmark(lib, args.n or 50)
        else:
            classify(lib, args.action, args.images or DEFAULTS[args.action], args.json)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except BlockingIOError:
        sys.exit("设备忙，请等另一个推理任务结束")
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        sys.exit(f"错误：{error}")

"""CPU and hardware inference with explicit, independently reported backends."""

from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np

import spr2801 as spr
from .compiler import digest
from .data import dataset, planar224
from .hardware import cnn
from . import native
from .weights import load, reference, logits, image_size


def checked(run, *files):
    manifest = json.loads((run / "manifest.json").read_text())
    for name in ("weights.npz", *files):
        if digest(run / name) != manifest[name]:
            raise ValueError(f"{name} 与编译记录不一致，请重新 build")


def probabilities(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def evaluate(run, source="mnist", limit=100, backend="compare", report=None, keep=False):
    run = Path(run)
    p = load(run / "weights.npz")
    x, y, labels = dataset(source, "test", limit, p["w1"].shape[1], image_size(p))
    if labels != p["labels"].tolist():
        raise ValueError("测试目录与训练标签不一致")
    n = len(y)
    channels = p["fc"].shape[1] // 49
    batch_size = 64 if image_size(p) == 28 else 1
    sdk = backend in ("chip", "compare")
    direct = backend in ("native", "native-compare")
    compare = backend in ("compare", "native-compare")
    hard = sdk or direct
    if sdk:
        checked(run, "features.model", "classifier.model")
        session = cnn(run / "features.model", keep, channels)
    elif direct:
        session = native.cnn(p, keep)
    elif backend == "cpu":
        session = nullcontext()
    else:
        raise ValueError("Unknown evaluation backend")
    stats = dict(
        backend=backend, source=str(source), samples=n, weights_sha256=digest(run / "weights.npz")
    )
    predictions, timings, cpu, errors = [], [], [], 0
    peak = 0
    scores = []
    with session as infer:
        for start in range(0, n, batch_size):
            batch = x[start : start + batch_size]
            if hard:
                features = []
                for img in batch:
                    t = time.perf_counter()
                    features.append(infer(img))
                    timings.append((time.perf_counter() - t) * 1000)
                features = np.stack(features)
            if compare or not hard:
                ref = reference(p, batch)
                if hard:
                    delta = np.abs(features.astype(np.int16) - ref)
                    errors += int(np.count_nonzero(delta))
                    peak = max(peak, int(delta.max()))
                    cpu.extend(logits(p, ref).argmax(1))
                else:
                    features = ref
            s = logits(p, features)
            if sdk and len(scores) < 64:
                scores.extend(s[: 64 - len(scores)])
            predictions.extend(s.argmax(1))
            if len(predictions) % 512 == 0 or len(predictions) == n:
                extra = f"  mismatched_values={errors}" if compare else ""
                print(
                    f"{backend}: {len(predictions)}/{n}  correct={int(np.sum(y[: len(predictions)] == predictions))}{extra}",
                    file=sys.stderr,
                    flush=True,
                )
    stats.update(correct=int(np.sum(y == predictions)), accuracy=float(np.mean(y == predictions)))
    if hard:
        stats.update(
            chip_call_mean_ms=float(np.mean(timings)), chip_call_p95_ms=float(np.percentile(timings, 95))
        )
    if sdk:
        # Independent check of the full SDK pipeline, including its FC and softmax.
        count = min(64, n)
        expected = probabilities(np.asarray(scores[:count]))
        mismatch, worst = 0, 0.0
        with spr.device(keep) as lib, spr.model(lib, run / "classifier.model") as handle:
            for i, img in enumerate(x[:count]):
                result, _ = spr.evaluate(lib, handle, planar224(img))
                k = result[0]["index"]
                mismatch += int(k != predictions[i])
                worst = max(worst, abs(result[0]["probability"] - float(expected[i, k])))
        stats.update(
            full_sdk_samples=count, full_sdk_top1_mismatches=mismatch, max_top1_probability_error=worst
        )
    if compare:
        stats.update(
            compared_values=n * channels * 49,
            mismatched_values=errors,
            max_abs_error=peak,
            top1_mismatches=int(np.sum(np.asarray(cpu) != predictions)),
            cpu_correct=int(np.sum(y == cpu)),
        )
    text = json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False)
    print(text, flush=True)
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(text + "\n")
    if errors or (compare and stats["top1_mismatches"]) or (sdk and (mismatch or worst > 1e-4)):
        raise RuntimeError("CPU 与硬件结果不一致，请检查报告")
    return stats


def predict(run, images, backend, invert=False, keep=False, jsonl=False):
    from .data import picture

    run = Path(run)
    p = load(run / "weights.npz")
    labels = p["labels"]
    if backend == "chip":
        checked(run, "classifier.model")
    with ExitStack() as stack:
        if backend == "chip":
            lib = stack.enter_context(spr.device(keep))
            handle = stack.enter_context(spr.model(lib, run / "classifier.model"))
        elif backend == "native":
            infer = stack.enter_context(native.cnn(p, keep))
        elif backend != "cpu":
            raise ValueError("Unknown prediction backend")
        for path in images:
            x = picture(path, p["w1"].shape[1], invert, image_size(p))
            if backend == "chip":
                items, _ = spr.evaluate(lib, handle, planar224(x))
                top = [(row["index"], row["probability"]) for row in items]
            else:
                features = infer(x)[None] if backend == "native" else reference(p, x[None])
                probs = probabilities(logits(p, features))[0]
                top = [(int(i), float(probs[i])) for i in np.argsort(-probs)[:5]]
            best, prob = top[0]
            if jsonl:
                rows = [dict(index=i, label=str(labels[i]), probability=v) for i, v in top]
                print(json.dumps(dict(file=str(path), backend=backend, result=rows), ensure_ascii=False))
            else:
                print(f"{path}   {labels[best]}   {prob:.2%}   [{backend}]")

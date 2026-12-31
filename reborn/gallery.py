"""Cosine search with a local Reborn model or optional vendor CDVA features."""

from contextlib import contextmanager
import hashlib
import io
import json

import numpy as np

import spr2801 as spr


def _model(run):
    if run is None:
        return None, "cdva", 512
    from .weights import load

    raw = (run / "weights.npz").read_bytes()
    p = load(io.BytesIO(raw))
    return p, hashlib.sha256(raw).hexdigest(), p["fc"].shape[1]


@contextmanager
def _extractor(p, keep):
    if p is None:
        with spr.device(keep) as lib, spr.model(lib, "cdva") as handle:

            def cdva(path):
                result, _ = spr.evaluate(lib, handle, spr.prepare(path))
                return spr.vector(result)

            yield cdva
    else:
        from .native import cnn
        from .data import picture
        from .weights import image_size

        with cnn(p, keep) as infer:

            def native_features(path):
                pixels = picture(path, p["w1"].shape[1], size=image_size(p))
                x = infer(pixels).reshape(-1).astype(np.float32)
                norm = np.linalg.norm(x)
                if not norm:
                    raise ValueError(f"{path} 的特征全零，请检查输入和权重")
                return x / norm

            yield native_features


def centroids(names, features):
    """Return one normalized mean embedding per top-level directory."""
    classes, groups = np.unique(names, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("至少需要两个含图片的类别子目录")
    sums = np.zeros((len(classes), np.shape(features)[1]), dtype=np.float32)
    np.add.at(sums, groups, features)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-8):
        raise ValueError("类别平均特征无效")
    return classes, sums / norms


def index(folder, dest, keep=False, classes=False, run=None):
    paths = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    )
    if not paths:
        raise ValueError("图库里没有图片")
    relative = [p.relative_to(folder) for p in paths]
    if classes and any(len(p.parts) < 2 for p in relative):
        raise ValueError("--classes 要求所有图片都在类别子目录中")
    if run is not None and dest.resolve() == (run / "weights.npz").resolve():
        raise ValueError("索引不能覆盖模型权重")
    model, source, _ = _model(run)
    with _extractor(model, keep) as embed:
        features = np.asarray([embed(p) for p in paths], dtype=np.float32)
    if classes:
        labels, features = centroids([p.parts[0] for p in relative], features)
        keys = {"labels": labels}
    else:
        keys = {"paths": [str(p) for p in relative]}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        np.savez_compressed(f, features=features, source=source, **keys)
    print(f"已索引 {len(paths)} 张图，生成 {len(features)} 条记录，保存在 {dest}")


def search(db, images, k, keep=False, run=None):
    model, source, size = _model(run)
    with np.load(db, allow_pickle=False) as data:
        previous = data["source"].item() if "source" in data else "cdva"
        if previous != source:
            raise ValueError("查询与建库模型不同，请使用相同的 --run 和权重")
        key = "label" if "labels" in data else "path"
        features, names = data["features"], data[key + "s"]
    if (
        names.ndim != 1
        or not names.size
        or names.dtype.kind != "U"
        or features.shape != (len(names), size)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("无效的图片索引")
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    with _extractor(model, keep) as embed:
        for path in images:
            x = embed(path)
            scores = np.clip(features @ x / np.linalg.norm(x), -1, 1)
            matches = [{key: str(names[i]), "cosine": float(scores[i])} for i in np.argsort(-scores)[:k]]
            print(
                json.dumps({"query": str(path), "matches": matches}, ensure_ascii=False, allow_nan=False)
            )

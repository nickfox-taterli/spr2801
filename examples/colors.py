"""Generate colored shapes for testing the SDK, training and import paths."""

from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ["blue", "green", "red"]


def generate(root):
    labels = LABELS
    for i, name in enumerate(labels):
        train = root / "train" / name
        train.mkdir(parents=True, exist_ok=True)
        for k in range(12):
            image = np.random.default_rng(i * 100 + k).integers(0, 48, (28, 28, 3), dtype=np.uint8)
            image[k // 3 : 22 + k // 2, 3:25, 2 - i] += 180
            Image.fromarray(image).save(train / f"{k}.png")
        folder = root / "test" / name
        folder.mkdir(parents=True, exist_ok=True)
        for j in range(3):
            image = np.random.default_rng(10 * i + j).integers(0, 32, (224, 224, 3), dtype=np.uint8)
            image[10 + j * 13 : 190 + j * 11, 30:210, 2 - i] += 180
            Image.fromarray(image).save(folder / f"{j}.png")


if __name__ == "__main__":
    generate(Path("runs/rgb"))
    print("Generated runs/rgb/train and runs/rgb/test")

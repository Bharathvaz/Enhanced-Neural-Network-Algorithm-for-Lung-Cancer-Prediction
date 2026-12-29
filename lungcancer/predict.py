"""Classify one image with a trained model. python -m lungcancer.predict scan.png --model mobilenetv2"""
import argparse
import os
from functools import lru_cache
from pathlib import Path

from .data import CLASSES, read_image
from .models import NAMES

FOLDER = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))


def trained():
    """Names of the models that have been trained."""
    return [name for name in NAMES if (FOLDER / f"{name}.keras").is_file()]


@lru_cache
def _load(path, changed):
    import keras
    return keras.models.load_model(path)


def predict(image_bytes, name):
    """Return (class, score) pairs, highest first. Raises ValueError if the file is not an image."""
    image = read_image(image_bytes)
    if image is None:
        raise ValueError("That file is not a readable image.")
    path = FOLDER / f"{name}.keras"
    scores = _load(path, path.stat().st_mtime).predict(image[None], verbose=0)[0]
    return sorted(zip(CLASSES, map(float, scores)), key=lambda pair: -pair[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=NAMES, default="mobilenetv2")
    args = parser.parse_args()
    if args.model not in trained():
        raise SystemExit("That model is not trained yet. Run python -m lungcancer.train first.")
    for label, score in predict(args.image.read_bytes(), args.model):
        print(f"{score:6.1%}  {label}")

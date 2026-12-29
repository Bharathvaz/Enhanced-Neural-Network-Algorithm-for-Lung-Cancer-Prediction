"""Compare the 2024 split with the clean split over several random splits.

python -m lungcancer.compare --data Dataset

The pretrained base never changes, so its output is calculated once and only the new layers are trained each time.
"""
import argparse
import json
from pathlib import Path

import keras
import numpy as np

from . import data, models

SEEDS = (43, 1, 2, 3, 4, 5, 6, 7)


def compare(folder, name, seeds=SEEDS, epochs=None, weights="imagenet"):
    """Return the test accuracy of one model for every split method and seed."""
    files, unique = data.find_images(folder, keep_copies=True), data.find_images(folder)
    images, _ = data.load(unique)
    row = {content: i for i, content in enumerate(unique.content)}
    results = {}
    for split in data.SPLITS:
        original = split == "original"
        layers = models.build(name, weights, original=original).layers
        base = 1 if original else 2                               # the clean version scales the pixels first
        frozen = keras.Sequential([keras.Input(images.shape[1:]), *layers[:base]])
        features = frozen.predict(images, batch_size=32, verbose=0)

        def pick(table):
            labels = np.eye(len(data.CLASSES), dtype="float32")[[data.CLASSES.index(c) for c in table.label]]
            return features[[row[c] for c in table.content]], labels

        accuracy, repeated = [], []
        for seed in seeds:
            keras.utils.set_random_seed(seed)
            fresh = models.build(name, weights=None, original=original)
            head = keras.Sequential([keras.Input(features.shape[1:]), *fresh.layers[base:]])
            head.compile(optimizer=type(fresh.optimizer)(0.001), loss=fresh.loss)
            train, _, test = data.SPLITS[split](files if original else unique, seed)
            head.fit(*pick(train), epochs=epochs or models.EPOCHS[name], batch_size=128, verbose=0)
            x, y = pick(test)
            accuracy.append(round(float(np.mean(head.predict(x, verbose=0).argmax(1) == y.argmax(1))), 4))
            repeated.append(data.repeated_share(train, test))
        results[split] = {"mean": round(float(np.mean(accuracy)), 4), "lowest": min(accuracy), "highest": max(accuracy),
                          "test_images_also_in_training": round(float(np.mean(repeated)), 4), "accuracy": accuracy}
        print(f"{models.NAMES[name]}, {split} split: mean {results[split]['mean']:.1%} "
              f"({min(accuracy):.1%} to {max(accuracy):.1%}), test images also in training: {np.mean(repeated):.0%}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with one folder of images per class")
    parser.add_argument("--out", type=Path, default=Path("results/comparison.json"))
    args = parser.parse_args()
    results = {name: compare(args.data, name) for name in models.NAMES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": SEEDS, "models": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()

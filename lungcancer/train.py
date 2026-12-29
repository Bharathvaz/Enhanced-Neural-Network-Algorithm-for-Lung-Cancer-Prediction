"""Train and test the models.

python -m lungcancer.train --data Dataset                      split first, then balance (recommended)
python -m lungcancer.train --data Dataset --split original     repeat the 2024 method
"""
import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from . import data, models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw_history(history, path):
    figure, axis = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history["accuracy"]) + 1)
    axis.plot(epochs, history["accuracy"], label="Training")
    axis.plot(epochs, history["val_accuracy"], label="Validation")
    axis.set(xlabel="Epoch", ylabel="Accuracy")
    axis.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def run(folder, names, split="clean", epochs=None, weights="imagenet", out="models", seed=43):
    keras.utils.set_random_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = data.find_images(folder, keep_copies=split == "original")      # the 2024 method kept copies
    train, validation, test = data.SPLITS[split](table, seed)
    repeated = data.repeated_share(train, test)
    print(f"{len(table)} images ({table.content.nunique()} different). Training {len(train)}, validation {len(validation)}, test {len(test)}.")
    print(f"Test images that are also in training: {repeated:.0%}")
    (x, y), checks, (x_test, y_test) = data.load(train), data.load(validation), data.load(test)
    summary = {"split": split, "seed": seed, "images": len(table), "different_images": int(table.content.nunique()), "training": len(train), "test": len(test),
               "test_images_also_in_training": round(repeated, 4), "models": {}}
    for name in names:
        model = models.build(name, weights, original=split == "original")
        history = model.fit(x, y, epochs=epochs or models.EPOCHS[name], batch_size=128, validation_data=checks, verbose=2).history
        truth, guess = y_test.argmax(1), model.predict(x_test, verbose=0).argmax(1)
        summary["models"][name] = {
            "test_accuracy": round(float(np.mean(truth == guess)), 4),
            "by_class": classification_report(truth, guess, labels=range(4), target_names=data.CLASSES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth, guess, labels=range(4)).tolist()}
        model.save(out / f"{name}.keras")
        draw_history(history, out / f"{name}_accuracy.png")
        print(f"{models.NAMES[name]} test accuracy: {summary['models'][name]['test_accuracy']:.2%}")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with one folder of images per class")
    parser.add_argument("--model", choices=[*models.NAMES, "both"], default="both")
    parser.add_argument("--split", choices=data.SPLITS, default="clean")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    run(args.data, list(models.NAMES) if args.model == "both" else [args.model], args.split, args.epochs, out=args.out, seed=args.seed)


if __name__ == "__main__":
    main()

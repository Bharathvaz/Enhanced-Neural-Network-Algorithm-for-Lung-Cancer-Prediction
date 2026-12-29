"""Find the CT images, balance the classes and split them into training and test sets."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

CLASSES = ["adenocarcinoma", "large cell carcinoma", "normal", "squamous cell carcinoma"]
SIZE = 224
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}


def class_of(folder):
    """Match a folder name to a class. Names such as large.cell.carcinoma_left.hilum_T2 also work."""
    name = folder.lower().replace(".", " ").replace("_", " ").replace("-", " ")
    return next((c for c in CLASSES if name.startswith(c)), None)


def find_images(folder, keep_copies=False):
    """List every image in a class folder. Exact copies of a file are dropped unless keep_copies is set."""
    rows = []
    for path in sorted(Path(folder).expanduser().rglob("*")):
        label = class_of(path.parent.name)
        if path.suffix.lower() in IMAGE_TYPES and label:
            rows.append((str(path), label, hashlib.sha256(path.read_bytes()).hexdigest()))
    if not rows:
        raise SystemExit(f"No images found in {folder}. It needs one folder per class: {', '.join(CLASSES)}.")
    table = pd.DataFrame(rows, columns=["path", "label", "content"])
    return table if keep_copies else table.drop_duplicates("content").reset_index(drop=True)


def balance(table, per_class, seed):
    """Give every class the same number of rows by sampling with replacement."""
    parts = [resample(table[table.label == c], replace=True, n_samples=per_class, random_state=seed) for c in CLASSES]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def split_original(table, seed=43):
    """The 2024 method: balance to 150 images a class, then hold out 20%, which is also used for validation."""
    train, test = _stratified(balance(table, 150, seed=23), 0.2, seed)
    return train, test, test


def split_clean(table, seed=43):
    """Split first, then balance only the training images, so no test image is ever seen in training."""
    rest, test = _stratified(table, 0.2, seed)
    train, validation = _stratified(rest, 0.2, seed)
    return balance(train, train.label.value_counts().max(), seed), validation, test


def _stratified(table, share, seed):
    return train_test_split(table, test_size=share, stratify=table.label, random_state=seed)


SPLITS = {"clean": split_clean, "original": split_original}


def repeated_share(train, test):
    """Share of test images that also appear in the training set."""
    return float(test.content.isin(set(train.content)).mean())


def read_image(data):
    """Decode image bytes to the 224 x 224 array the models expect. Returns None if it is not an image."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def load(table):
    """Return the images and one-hot labels for a table of paths."""
    images = [read_image(Path(p).read_bytes()) for p in table.path]
    broken = [p for p, image in zip(table.path, images) if image is None]
    if broken:
        raise SystemExit(f"These files are not readable images: {broken[:5]}")
    labels = np.eye(len(CLASSES), dtype="float32")[[CLASSES.index(c) for c in table.label]]
    return np.stack(images), labels

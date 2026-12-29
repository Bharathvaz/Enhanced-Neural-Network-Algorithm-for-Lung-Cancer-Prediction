import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "web")]
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

FOLDERS = {"adenocarcinoma": 20, "large.cell.carcinoma_left.hilum_T2": 12, "normal": 15, "squamous cell carcinoma": 16}


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """Small made-up images in the same folder layout. They are not medical images."""
    root = tmp_path_factory.mktemp("Dataset")
    rng = np.random.default_rng(7)
    for number, (folder, count) in enumerate(FOLDERS.items()):
        (root / folder).mkdir()
        for i in range(count):
            image = rng.integers(0, 60, (72, 80, 3), dtype=np.uint8)
            image[:, number * 20:(number + 1) * 20] += 150
            cv2.imwrite(str(root / folder / f"{i}.png"), image)
    copy = root / "normal" / "0.png"
    (root / "normal" / "0 (2).png").write_bytes(copy.read_bytes())
    (root / "normal" / "Thumbs.db").write_text("not an image")
    return root

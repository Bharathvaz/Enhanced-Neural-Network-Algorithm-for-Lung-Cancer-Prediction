import json

import numpy as np
import pytest

from lungcancer import compare, models, train


@pytest.mark.parametrize("name,total,trainable", [("vgg16", 15583812, 869124), ("mobilenetv2", 10286788, 8028804)])
def test_same_size_as_2024_notebook(name, total, trainable):
    model = models.build(name, weights=None, original=True)
    assert model.count_params() == total
    assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) == trainable


def test_training_saves_everything(dataset, tmp_path):
    """Runs the whole training step with random starting weights, so nothing is downloaded."""
    result = train.run(dataset, ["mobilenetv2"], epochs=1, weights=None, out=tmp_path)
    assert result["test_images_also_in_training"] == 0
    assert sum(map(sum, result["models"]["mobilenetv2"]["confusion_matrix"])) == result["test"]
    assert json.loads((tmp_path / "metrics.json").read_text()) == result
    assert (tmp_path / "mobilenetv2.keras").is_file() and (tmp_path / "mobilenetv2_accuracy.png").is_file()


def test_comparison_covers_both_splits(dataset):
    result = compare.compare(dataset, "mobilenetv2", seeds=(1,), epochs=1, weights=None)
    assert set(result) == {"clean", "original"}
    assert result["clean"]["test_images_also_in_training"] == 0 < result["original"]["test_images_also_in_training"]

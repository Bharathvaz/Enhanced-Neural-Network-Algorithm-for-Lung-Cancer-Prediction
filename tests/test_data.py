import pandas as pd
import pytest

from lungcancer import data


def test_finds_each_image_once(dataset):
    table = data.find_images(dataset)
    assert table.label.value_counts().to_dict() == {
        "adenocarcinoma": 20, "squamous cell carcinoma": 16, "normal": 15, "large cell carcinoma": 12}
    assert table.content.is_unique
    assert len(data.find_images(dataset, keep_copies=True)) == len(table) + 1


def test_clean_split_never_shares_images(dataset):
    for seed in range(5):
        train, validation, test = data.split_clean(data.find_images(dataset), seed)
        assert data.repeated_share(train, test) == data.repeated_share(train, validation) == data.repeated_share(validation, test) == 0
        assert train.label.value_counts().nunique() == 1             # balanced
        assert test.content.is_unique and set(test.label) == set(data.CLASSES)


def test_original_split_repeats_images():
    """With the 2024 class sizes, many test images were also in training."""
    sizes = {"adenocarcinoma": 195, "squamous cell carcinoma": 155, "normal": 148, "large cell carcinoma": 115}
    table = pd.DataFrame([(f"{c}/{i}", c, f"{c}/{i}") for c, n in sizes.items() for i in range(n)], columns=["path", "label", "content"])
    train, validation, test = data.split_original(table)
    assert (len(train), len(test)) == (480, 120)
    assert validation is test
    assert 0.4 < data.repeated_share(train, test) < 0.75


def test_unreadable_and_missing(tmp_path):
    assert data.read_image(b"not an image") is None
    with pytest.raises(SystemExit):
        data.find_images(tmp_path)

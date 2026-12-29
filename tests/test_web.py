import django
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client

from lungcancer import data, models, predict

django.setup()


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "FOLDER", tmp_path)
    return Client(headers={"host": "localhost"})


def upload(page, content, name="scan.png", algorithm="mobilenetv2"):
    return page.post("/", {"image": SimpleUploadedFile(name, content), "algorithm": algorithm}).content.decode()


def test_page_opens_without_a_model(page, dataset):
    assert "No model is trained yet" in page.get("/").content.decode()
    assert "MobileNetV2 is not trained yet" in upload(page, (dataset / "normal" / "1.png").read_bytes())


def test_prediction_from_a_saved_model(page, dataset, tmp_path):
    models.build("mobilenetv2", weights=None).save(tmp_path / "mobilenetv2.keras")
    html = upload(page, (dataset / "normal" / "1.png").read_bytes())
    assert "Highest score from MobileNetV2" in html and "data:image/png;base64," in html
    assert all(label.capitalize() in html for label in data.CLASSES)
    assert "not a readable image" in upload(page, b"\x89PNG broken file")


def test_rejects_wrong_files(page):
    assert "Choose a PNG or JPEG image" in upload(page, b"<script>", "scan.png")
    assert "smaller than 5 MB" in upload(page, b"\x89PNG" + b"0" * (5 * 1024 * 1024))

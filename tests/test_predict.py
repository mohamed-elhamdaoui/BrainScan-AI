"""Tests unitaires pour le module de prédiction (src/predict.py)."""

import cv2
import numpy as np
import pytest

from src.model import build_baseline_cnn, compile_model
from src.predict import (
    load_trained_model,
    predict_bytes,
    predict_from_tensor,
    predict_image,
)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


@pytest.fixture
def saved_model_path(tmp_path):
    """Sauvegarde un petit CNN non entraîné dans tmp_path pour tester le chargement."""
    model = compile_model(build_baseline_cnn())
    path = tmp_path / "test_cnn.keras"
    model.save(path)
    return path


def _creer_image_jpg(path, couleur=False):
    forme = (90, 120, 3) if couleur else (90, 120)
    img = np.full(forme, 140, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return path


def test_load_trained_model_charge_et_echoue_si_absent(saved_model_path, tmp_path):
    loaded = load_trained_model(saved_model_path)
    assert loaded.input_shape == (None, 128, 128, 1)

    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path / "inexistant.keras")


def test_predict_image_et_bytes_coherents(saved_model_path, tmp_path):
    model = load_trained_model(saved_model_path)
    img_path = _creer_image_jpg(tmp_path / "irm_rgb.jpg", couleur=True)

    res_path = predict_image(img_path, model, CLASSES)
    res_bytes = predict_bytes(img_path.read_bytes(), model, CLASSES)

    assert res_path["predicted_class"] in CLASSES
    assert res_path["predicted_class"] == res_bytes["predicted_class"]
    assert 0.0 <= res_path["confidence"] <= 1.0
    assert np.isclose(sum(res_path["probabilities"].values()), 1.0, atol=1e-5)
    assert set(res_path["probabilities"].keys()) == set(CLASSES)
    assert res_path["confidence"] == max(res_path["probabilities"].values())


def test_predict_image_erreurs_fichier_absent_ou_corrompu(saved_model_path, tmp_path):
    model = load_trained_model(saved_model_path)

    with pytest.raises(FileNotFoundError):
        predict_image(tmp_path / "absente.jpg", model, CLASSES)

    corrompu = tmp_path / "corrompu.jpg"
    corrompu.write_bytes(b"pas une image")
    with pytest.raises(ValueError):
        predict_image(corrompu, model, CLASSES)

    with pytest.raises(ValueError):
        predict_bytes(b"", model, CLASSES)


def test_predict_from_tensor_refuse_mauvais_nombre_classes(saved_model_path):
    model = load_trained_model(saved_model_path)
    tensor = np.zeros((1, 128, 128, 1), dtype=np.float32)

    with pytest.raises(ValueError):
        predict_from_tensor(model, tensor, ["glioma", "notumor"])

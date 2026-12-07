"""Tests unitaires pour l'architecture CNN (src/model.py)."""

import numpy as np
import pytest

from src.model import DEFAULT_INPUT_SHAPE, DEFAULT_NUM_CLASSES, build_baseline_cnn, compile_model


def test_build_baseline_cnn_formes_entree_sortie():
    model = build_baseline_cnn()
    assert model.input_shape == (None, *DEFAULT_INPUT_SHAPE)
    assert model.output_shape == (None, DEFAULT_NUM_CLASSES)


def test_build_baseline_cnn_prediction_probabilites():
    model = build_baseline_cnn()
    faux_lot = np.zeros((2, *DEFAULT_INPUT_SHAPE), dtype=np.float32)
    probas = model.predict(faux_lot, verbose=0)

    assert probas.shape == (2, DEFAULT_NUM_CLASSES)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)
    assert np.all((probas >= 0.0) & (probas <= 1.0))


def test_compile_model_configure_loss_et_metriques():
    model = compile_model(build_baseline_cnn(), learning_rate=1e-3)
    assert model.loss == "sparse_categorical_crossentropy"
    assert model.optimizer is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_shape": (128, 128)},
        {"num_classes": 1},
        {"dropout_rate": 1.0},
    ],
)
def test_build_baseline_cnn_parametres_invalides(kwargs):
    with pytest.raises(ValueError):
        build_baseline_cnn(**kwargs)

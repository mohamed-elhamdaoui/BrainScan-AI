"""Tests unitaires pour les architectures CNN (src/model.py)."""

import numpy as np
import pytest

from src.model import (
    DEFAULT_INPUT_SHAPE,
    DEFAULT_NUM_CLASSES,
    build_baseline_cnn,
    build_data_augmentation,
    build_improved_cnn,
    compile_model,
)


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


def test_build_improved_cnn_formes_et_probabilites():
    model = compile_model(build_improved_cnn(use_augmentation=True))
    assert model.input_shape == (None, *DEFAULT_INPUT_SHAPE)
    assert model.output_shape == (None, DEFAULT_NUM_CLASSES)

    faux_lot = np.random.default_rng(42).random((3, *DEFAULT_INPUT_SHAPE), dtype=np.float32)
    probas_1 = model(faux_lot, training=False).numpy()
    probas_2 = model(faux_lot, training=False).numpy()

    assert probas_1.shape == (3, DEFAULT_NUM_CLASSES)
    assert np.allclose(probas_1.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(probas_1, probas_2)


def test_data_augmentation_inactive_en_inference():
    aug = build_data_augmentation()
    lot = np.random.default_rng(7).random((2, *DEFAULT_INPUT_SHAPE), dtype=np.float32)

    sortie_inf = aug(lot, training=False).numpy()
    assert sortie_inf.shape == lot.shape
    assert np.allclose(sortie_inf, lot)


def test_compile_model_configure_loss_et_metriques():
    model = compile_model(build_baseline_cnn(), learning_rate=1e-3)
    assert model.loss == "sparse_categorical_crossentropy"
    assert model.optimizer is not None


@pytest.mark.parametrize("builder", [build_baseline_cnn, build_improved_cnn])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_shape": (128, 128)},
        {"num_classes": 1},
        {"dropout_rate": 1.0},
    ],
)
def test_cnn_builders_parametres_invalides(builder, kwargs):
    with pytest.raises(ValueError):
        builder(**kwargs)

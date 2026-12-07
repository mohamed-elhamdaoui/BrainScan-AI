"""Tests unitaires pour les utilitaires de l'application Streamlit (app/streamlit_app.py)."""

import io

import pytest
from PIL import Image

from app.streamlit_app import (
    format_probabilities_table,
    inspect_image_metadata,
    list_available_models,
)


def test_list_available_models_priorise_improved_puis_baseline(tmp_path):
    (tmp_path / "autre.keras").write_bytes(b"x")
    (tmp_path / "baseline_cnn.keras").write_bytes(b"x")
    (tmp_path / "improved_cnn.keras").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignorer", encoding="utf-8")

    names = [p.name for p in list_available_models(tmp_path)]
    assert names == ["improved_cnn.keras", "baseline_cnn.keras", "autre.keras"]
    assert list_available_models(tmp_path / "absent") == []


def test_inspect_image_metadata_valide_et_erreurs():
    buf = io.BytesIO()
    Image.new("RGB", (150, 100)).save(buf, format="JPEG")
    w, h, mode = inspect_image_metadata(buf.getvalue())
    assert (w, h, mode) == (150, 100, "RGB")

    with pytest.raises(ValueError):
        inspect_image_metadata(b"")
    with pytest.raises(ValueError):
        inspect_image_metadata(b"donnees invalides")


def test_format_probabilities_table_trie_decroissant():
    df = format_probabilities_table(
        {"glioma": 0.1, "meningioma": 0.65, "notumor": 0.2, "pituitary": 0.05}
    )
    assert list(df["Classe"]) == ["meningioma", "notumor", "glioma", "pituitary"]
    assert list(df["Probabilité (%)"]) == [65.0, 20.0, 10.0, 5.0]

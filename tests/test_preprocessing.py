"""Tests du prétraitement (src/data_loader.py).

Les tests créent leurs propres petites images dans un dossier temporaire :
ils n'utilisent jamais le vrai dataset et ne dépendent pas de lui.

Lancer depuis la racine du projet :
    python -m pytest tests -v
"""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    IMG_SIZE,
    load_class_names,
    load_image,
    load_split,
    preprocess_gray,
    to_model_input,
)


# ----------------------------------------------------------------------------
# Outils pour fabriquer de petites images de test
# ----------------------------------------------------------------------------
def ecrire_image(chemin, valeur, hauteur=100, largeur=60, couleur=False):
    """Écrit une image uniforme (tous les pixels = valeur) ; en BGR si couleur=True."""
    forme = (hauteur, largeur, 3) if couleur else (hauteur, largeur)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(chemin), np.full(forme, valeur, dtype=np.uint8))


@pytest.fixture
def mini_dataset(tmp_path):
    """4 classes x 6 images. La valeur de gris d'une image dépend de sa classe :
    classe c -> gris 40 * (c + 1). On peut donc retrouver la classe d'une image
    en regardant sa luminosité moyenne (utile pour tester l'alignement image/label).
    Ajoute aussi un fichier corrompu référencé dans 'train'.
    """
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    data_dir = tmp_path / "Data"
    lignes = []
    for c, nom in enumerate(classes):
        for i in range(6):
            rel = f"{nom}/{nom}_{i}.jpg"
            ecrire_image(data_dir / rel, 40 * (c + 1), hauteur=100 + 10 * i, largeur=60)
            ensemble = "test" if i == 0 else ("val" if i == 1 else "train")
            lignes.append({"chemin_rel": rel, "classe": nom, "label": c, "ensemble": ensemble})

    (data_dir / "glioma").mkdir(exist_ok=True)
    (data_dir / "glioma" / "corrompu.jpg").write_bytes(b"ceci n'est pas une image")
    lignes.append({"chemin_rel": "glioma/corrompu.jpg", "classe": "glioma", "label": 0, "ensemble": "train"})

    split_csv = tmp_path / "split.csv"
    pd.DataFrame(lignes).to_csv(split_csv, index=False)
    return split_csv, data_dir, classes


# ----------------------------------------------------------------------------
# preprocess_gray
# ----------------------------------------------------------------------------
def test_preprocess_gray_donne_la_taille_cible_pour_une_image_non_carree():
    img = np.zeros((300, 168), dtype=np.uint8)
    sortie = preprocess_gray(img)
    assert sortie.shape == (IMG_SIZE, IMG_SIZE)
    assert sortie.dtype == np.uint8


def test_preprocess_gray_conserve_une_image_uniforme():
    sortie = preprocess_gray(np.full((200, 300), 77, dtype=np.uint8))
    assert (sortie == 77).all()


def test_preprocess_gray_refuse_une_image_couleur():
    with pytest.raises(ValueError):
        preprocess_gray(np.zeros((50, 50, 3), dtype=np.uint8))


# ----------------------------------------------------------------------------
# load_image
# ----------------------------------------------------------------------------
def test_load_image_renvoie_une_image_grise_128x128(tmp_path):
    chemin = tmp_path / "ok.jpg"
    ecrire_image(chemin, 120, hauteur=90, largeur=200)
    img = load_image(chemin)
    assert img.shape == (IMG_SIZE, IMG_SIZE)
    assert img.dtype == np.uint8


def test_load_image_convertit_une_image_couleur_en_un_canal(tmp_path):
    chemin = tmp_path / "couleur.png"
    ecrire_image(chemin, 150, couleur=True)
    img = load_image(chemin)
    assert img.ndim == 2 and img.shape == (IMG_SIZE, IMG_SIZE)


def test_load_image_conversion_en_gris_pese_les_trois_canaux(tmp_path):
    """Canaux B, V, R différents : le gris doit valoir 0,299 R + 0,587 V + 0,114 B,
    et non un seul canal (la couleur disparaît, la luminosité reste)."""
    chemin = tmp_path / "couleur_reelle.png"
    img_bgr = np.zeros((100, 150, 3), dtype=np.uint8)
    img_bgr[..., 0] = 10     # bleu
    img_bgr[..., 1] = 100    # vert
    img_bgr[..., 2] = 200    # rouge
    assert cv2.imwrite(str(chemin), img_bgr)
    img = load_image(chemin)
    assert abs(int(img[0, 0]) - 120) <= 2      # 0,299*200 + 0,587*100 + 0,114*10 ≈ 120


def test_load_image_renvoie_none_pour_un_fichier_corrompu(tmp_path):
    chemin = tmp_path / "corrompu.jpg"
    chemin.write_bytes(b"pas une image")
    assert load_image(chemin) is None


def test_load_image_renvoie_none_pour_un_fichier_absent(tmp_path):
    assert load_image(tmp_path / "n_existe_pas.jpg") is None


# ----------------------------------------------------------------------------
# to_model_input
# ----------------------------------------------------------------------------
def test_to_model_input_normalise_entre_0_et_1_en_float32():
    X = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)      # (1, 2, 2)
    sortie = to_model_input(X)
    assert sortie.shape == (1, 2, 2, 1)
    assert sortie.dtype == np.float32
    assert sortie.min() == 0.0 and sortie.max() == 1.0
    assert sortie[0, 0, 1, 0] == pytest.approx(1.0)
    assert sortie[0, 1, 0, 0] == pytest.approx(128 / 255)


def test_to_model_input_accepte_une_seule_image_2d():
    sortie = to_model_input(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8))
    assert sortie.shape == (1, IMG_SIZE, IMG_SIZE, 1)


def test_to_model_input_refuse_une_forme_invalide():
    with pytest.raises(ValueError):
        to_model_input(np.zeros((2, 3, 4, 5), dtype=np.uint8))


def test_to_model_input_ne_modifie_pas_le_tableau_d_origine():
    X = np.full((1, 4, 4), 200, dtype=np.uint8)
    to_model_input(X)
    assert X.dtype == np.uint8 and (X == 200).all()


# ----------------------------------------------------------------------------
# load_class_names
# ----------------------------------------------------------------------------
def test_load_class_names_conserve_l_ordre(tmp_path):
    chemin = tmp_path / "class_names.json"
    chemin.write_text(json.dumps({"classes": ["b", "a", "c"]}), encoding="utf-8")
    assert load_class_names(chemin) == ["b", "a", "c"]      # l'indice = le numéro de classe


# ----------------------------------------------------------------------------
# load_split
# ----------------------------------------------------------------------------
def test_load_split_formes_et_types(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    X, y, chemins, echecs = load_split(split_csv, data_dir, "val")
    assert X.shape == (4, IMG_SIZE, IMG_SIZE) and X.dtype == np.uint8
    assert y.shape == (4,) and y.dtype == np.int64
    assert len(chemins) == len(X) == len(y)
    assert echecs == []


def test_load_split_garde_seulement_l_ensemble_demande(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    split = pd.read_csv(split_csv)
    _, _, chemins, _ = load_split(split_csv, data_dir, "test")
    attendu = set(split.loc[split["ensemble"] == "test", "chemin_rel"])
    assert set(chemins) == attendu


def test_load_split_signale_et_ignore_le_fichier_corrompu(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    X, y, chemins, echecs = load_split(split_csv, data_dir, "train")
    assert echecs == ["glioma/corrompu.jpg"]
    assert "glioma/corrompu.jpg" not in chemins
    assert len(X) == len(y) == len(chemins) == 4 * 4        # 4 classes x 4 images valides


def test_load_split_alignement_image_label(mini_dataset):
    """X[i] et y[i] doivent toujours correspondre, même après le mélange."""
    split_csv, data_dir, _ = mini_dataset
    X, y, _, _ = load_split(split_csv, data_dir, "train", shuffle=True)
    for image, label in zip(X, y):
        assert image.mean() == pytest.approx(40 * (label + 1), abs=1)


def test_load_split_alignement_chemin_label(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    split = pd.read_csv(split_csv)
    label_de = dict(zip(split["chemin_rel"], split["label"]))
    _, y, chemins, _ = load_split(split_csv, data_dir, "train")
    assert all(y[i] == label_de[chemins[i]] for i in range(len(y)))


def test_load_split_melange_reproductible(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    _, _, ch1, _ = load_split(split_csv, data_dir, "train", seed=42)
    _, _, ch2, _ = load_split(split_csv, data_dir, "train", seed=42)
    _, _, ch3, _ = load_split(split_csv, data_dir, "train", seed=7)
    assert ch1 == ch2                      # même graine -> même ordre
    assert ch1 != ch3                      # autre graine -> ordre différent
    assert sorted(ch1) == sorted(ch3)      # mais les mêmes images


def test_load_split_sans_melange_garde_l_ordre_du_csv(mini_dataset):
    split_csv, data_dir, _ = mini_dataset
    split = pd.read_csv(split_csv)
    attendu = split.loc[split["ensemble"] == "val", "chemin_rel"].tolist()
    _, _, chemins, _ = load_split(split_csv, data_dir, "val", shuffle=False)
    assert chemins == attendu

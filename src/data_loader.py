"""Chargement et prétraitement des images pour BrainScan AI.

Prétraitement appliqué à chaque image (décisions du projet) :
    1. lecture en niveaux de gris (1 canal)      -> cv2.IMREAD_GRAYSCALE
    2. redimensionnement 128 x 128 par étirement  -> cv2.resize(..., INTER_AREA)
    3. (au moment d'alimenter le modèle) division par 255 -> valeurs dans [0, 1]

Le même prétraitement doit être utilisé à l'entraînement, à l'évaluation et dans
l'application Streamlit.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMG_SIZE = 128
SEED = 42


def load_class_names(path):
    """Lit la liste des classes sauvegardée ; l'indice dans la liste = numéro de la classe."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["classes"]


def preprocess_gray(img, size=IMG_SIZE):
    """Redimensionne une image en niveaux de gris (tableau 2D uint8) en size x size.

    L'image est étirée (les proportions ne sont pas conservées) avec INTER_AREA,
    l'interpolation recommandée pour réduire une image.
    """
    if img.ndim != 2:
        raise ValueError("preprocess_gray attend une image en niveaux de gris (tableau 2D).")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_image(path, size=IMG_SIZE):
    """Lit une image et la prétraite. Renvoie None si le fichier est illisible."""
    try:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)   # renvoie None si échec
        if img is None:
            return None
        return preprocess_gray(img, size)
    except Exception:
        return None


def load_split(split_csv, data_dir, ensemble, size=IMG_SIZE, shuffle=True, seed=SEED):
    """Charge toutes les images d'un ensemble ('train', 'val' ou 'test').

    Renvoie quatre éléments, alignés par indice :
        X       : tableau uint8 de forme (N, size, size)
        y       : tableau int64 de forme (N,), le numéro de classe de chaque image
        chemins : liste des chemins relatifs ('classe/fichier.jpg')
        echecs  : liste des fichiers illisibles, ignorés
    Avec shuffle=True, les images sont mélangées (graine fixe) ; images et labels
    gardent le même indice.
    """
    df = pd.read_csv(split_csv)
    df = df[df["ensemble"] == ensemble]
    if shuffle:
        df = df.sample(frac=1, random_state=seed)

    images, labels, chemins, echecs = [], [], [], []
    for chemin_rel, label in zip(df["chemin_rel"], df["label"]):
        img = load_image(Path(data_dir) / chemin_rel, size)
        if img is None:
            echecs.append(chemin_rel)
            continue
        images.append(img)
        labels.append(label)
        chemins.append(chemin_rel)

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int64)
    return X, y, chemins, echecs


def to_model_input(X):
    """Prépare des images uint8 pour le modèle : normalise dans [0, 1] et ajoute l'axe canal.

    Accepte une image (H, W) ou un lot (N, H, W) ; renvoie un tableau float32
    de forme (N, H, W, 1).
    """
    X = np.asarray(X)
    if X.ndim == 2:
        X = X[np.newaxis]
    if X.ndim != 3:
        raise ValueError("to_model_input attend un tableau (H, W) ou (N, H, W).")
    return (X.astype(np.float32) / 255.0)[..., np.newaxis]

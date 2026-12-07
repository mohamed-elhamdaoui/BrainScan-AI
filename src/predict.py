"""Module de prédiction réutilisable pour BrainScan AI.

Applique exactement le même prétraitement que pendant l'entraînement
(via src/data_loader.py : niveaux de gris, 128 x 128, étirement, / 255.0)
à partir d'un chemin de fichier ou d'octets bruts (ex. téléversement Streamlit).
"""

from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from src.data_loader import (
    IMG_SIZE,
    load_class_names,
    load_image,
    preprocess_gray,
    to_model_input,
)

__all__ = [
    "load_class_names",
    "load_trained_model",
    "prepare_image_from_bytes",
    "prepare_image_from_path",
    "predict_from_tensor",
    "predict_image",
    "predict_bytes",
]


def load_trained_model(model_path, compile=False):
    """Charge un modèle Keras sauvegardé (.keras) après vérification de sa présence."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    return keras.models.load_model(path, compile=compile)


def prepare_image_from_path(image_path, size=IMG_SIZE):
    """Lit une image sur disque et la prépare en tenseur (1, size, size, 1)."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image introuvable : {path}")

    img = load_image(path, size=size)
    if img is None:
        raise ValueError(f"Impossible de décoder l'image : {path}")
    return to_model_input(img)


def prepare_image_from_bytes(raw_bytes, size=IMG_SIZE):
    """Décode des octets d'image (ex. Streamlit) et prépare un tenseur (1, size, size, 1)."""
    if not raw_bytes:
        raise ValueError("Le fichier image fourni est vide.")

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Impossible de décoder les octets fournis comme une image valide.")

    resized = preprocess_gray(img, size=size)
    return to_model_input(resized)


def predict_from_tensor(model, tensor, class_names):
    """Exécute l'inférence sur un tenseur (1, H, W, 1) et formate les probabilités."""
    if len(class_names) < 2:
        raise ValueError("class_names doit contenir au moins 2 classes.")
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError("predict_from_tensor attend un tenseur de forme (1, H, W, 1).")

    probas = np.asarray(model(tensor, training=False).numpy()[0], dtype=np.float64)
    if len(probas) != len(class_names):
        raise ValueError(
            f"Nombre de sorties du modèle ({len(probas)}) différent du nombre de classes ({len(class_names)})."
        )

    best_idx = int(np.argmax(probas))
    probabilities = {name: float(prob) for name, prob in zip(class_names, probas)}

    return {
        "predicted_class": class_names[best_idx],
        "confidence": float(probas[best_idx]),
        "probabilities": probabilities,
    }


def predict_image(image_path, model, class_names, size=IMG_SIZE):
    """Prédit la classe d'une image stockée sur disque."""
    tensor = prepare_image_from_path(image_path, size=size)
    return predict_from_tensor(model, tensor, class_names)


def predict_bytes(raw_bytes, model, class_names, size=IMG_SIZE):
    """Prédit la classe d'une image fournie en mémoire (octets)."""
    tensor = prepare_image_from_bytes(raw_bytes, size=size)
    return predict_from_tensor(model, tensor, class_names)

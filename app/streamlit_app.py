"""Interface web Streamlit pour la classification d'IRM cérébrales (BrainScan AI).

Ce prototype pédagogique charge un modèle CNN entraîné (.keras), applique exactement
le même prétraitement qu'à l'entraînement (via src/predict.py et src/data_loader.py)
et affiche la classe prédite ainsi que les probabilités par classe.

Lancer depuis la racine du projet :
    streamlit run app/streamlit_app.py
"""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import IMG_SIZE
from src.predict import (
    load_class_names,
    load_trained_model,
    predict_from_tensor,
    prepare_image_from_bytes,
)

MODELS_DIR = PROJECT_ROOT / "models"
CLASSES_PATH = PROJECT_ROOT / "reports" / "class_names.json"

PREFERRED_MODEL_ORDER = ("improved_cnn.keras", "baseline_cnn.keras")

CLASS_INFO = {
    "glioma": {
        "label": "Gliome (Glioma)",
        "description": "Tumeur issue des cellules gliales du cerveau ou de la moelle épinière.",
    },
    "meningioma": {
        "label": "Méningiome (Meningioma)",
        "description": "Tumeur se développant à partir des méninges entourant le cerveau.",
    },
    "notumor": {
        "label": "Aucune tumeur (No Tumor)",
        "description": "Aucune tumeur détectée sur la coupe IRM selon le modèle.",
    },
    "pituitary": {
        "label": "Tumeur hypophysaire (Pituitary)",
        "description": "Tumeur située au niveau de l'hypophyse, à la base du cerveau.",
    },
}


def list_available_models(models_dir=MODELS_DIR):
    """Retourne les modèles .keras disponibles en priorisant improved puis baseline."""
    directory = Path(models_dir)
    if not directory.is_dir():
        return []

    found = {p.name: p for p in directory.glob("*.keras") if p.is_file()}
    ordered = [found.pop(name) for name in PREFERRED_MODEL_ORDER if name in found]
    ordered.extend(found[name] for name in sorted(found))
    return ordered


def inspect_image_metadata(raw_bytes):
    """Lit les dimensions et le mode couleur d'origine d'une image en mémoire."""
    if not raw_bytes:
        raise ValueError("Le fichier téléversé est vide.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.size[0], img.size[1], img.mode
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Le fichier fourni n'est pas une image valide ou lisible.") from exc


def format_probabilities_table(probabilities):
    """Formate les probabilités par classe dans un DataFrame trié décroissant."""
    rows = [
        {
            "Classe": cls_name,
            "Description": CLASS_INFO.get(cls_name, {}).get("label", cls_name),
            "Probabilité (%)": round(prob * 100.0, 2),
        }
        for cls_name, prob in probabilities.items()
    ]
    return pd.DataFrame(rows).sort_values("Probabilité (%)", ascending=False).reset_index(drop=True)


@st.cache_resource(show_spinner="Chargement du modèle CNN...")
def get_cached_model(model_path_str):
    """Charge et met en cache le modèle Keras pour éviter les rechargements."""
    return load_trained_model(model_path_str, compile=False)


@st.cache_data
def get_cached_classes(classes_path_str):
    """Charge et met en cache l'ordre officiel des classes."""
    return load_class_names(classes_path_str)


def render_sidebar(available_models):
    """Affiche la barre latérale (sélection du modèle et paramètres du pipeline)."""
    with st.sidebar:
        st.header("Configuration")

        selected_model = None
        if not available_models:
            st.error("Aucun modèle `.keras` trouvé dans `models/`.")
        else:
            selected_model = st.selectbox(
                "Modèle CNN actif",
                options=available_models,
                format_func=lambda p: p.name,
                help="Choisissez le modèle sauvegardé à utiliser pour l'inférence.",
            )

        st.divider()
        st.subheader("Prétraitement appliqué")
        st.markdown(
            f"- **Canaux :** 1 (niveaux de gris)\n"
            f"- **Dimensions :** `{IMG_SIZE} × {IMG_SIZE}` (étirement)\n"
            f"- **Normalisation :** `[0, 1]` (`float32`)\n"
            f"- **Classes :** 4 (`glioma`, `meningioma`, `notumor`, `pituitary`)"
        )

        st.divider()
        st.subheader("À propos des classes")
        for cls_key, info in CLASS_INFO.items():
            st.markdown(f"**{info['label']}** (`{cls_key}`) : {info['description']}")

    return selected_model


def main():
    st.set_page_config(
        page_title="BrainScan AI — Classification IRM",
        page_icon="🧠",
        layout="wide",
    )

    st.title("🧠 BrainScan AI — Classification d'IRM Cérébrales")
    st.caption("Prototype pédagogique basé sur un réseau de neurones convolutifs (CNN, TensorFlow/Keras).")

    st.warning(
        "**Avertissement médical :** Ce projet est exclusivement éducatif. "
        "Il ne s'agit pas d'un dispositif médical et ses prédictions ne doivent jamais être utilisées "
        "pour établir un diagnostic clinique."
    )

    available_models = list_available_models(MODELS_DIR)
    selected_model_path = render_sidebar(available_models)

    if not CLASSES_PATH.is_file():
        st.error(
            f"Fichier des classes introuvable : `{CLASSES_PATH}`. "
            "Exécutez d'abord le notebook `01d_labels_et_split.ipynb`."
        )
        return

    if selected_model_path is None:
        st.info(
            "Entraînez d'abord un modèle via `notebooks/02_cnn_training.ipynb` "
            "ou `notebooks/02b_cnn_improved.ipynb` pour générer un fichier `.keras` dans `models/`."
        )
        return

    try:
        class_names = get_cached_classes(str(CLASSES_PATH))
        model = get_cached_model(str(selected_model_path))
    except Exception as exc:
        st.error(f"Erreur lors du chargement du modèle ou des classes : {exc}")
        return

    uploaded_file = st.file_uploader(
        "Téléversez une image d'IRM cérébrale (JPG, JPEG ou PNG)",
        type=["jpg", "jpeg", "png"],
        help="L'image sera automatiquement convertie en niveaux de gris 128×128 avant la prédiction.",
    )

    if uploaded_file is None:
        st.info("Sélectionnez une image IRM ci-dessus pour lancer l'analyse.")
        return

    raw_bytes = uploaded_file.getvalue()

    try:
        orig_w, orig_h, orig_mode = inspect_image_metadata(raw_bytes)
        tensor = prepare_image_from_bytes(raw_bytes, size=IMG_SIZE)
        result = predict_from_tensor(model, tensor, class_names)
    except ValueError as exc:
        st.error(f"Image invalide : {exc}")
        return
    except Exception as exc:
        st.error(f"Erreur inattendue pendant l'analyse : {exc}")
        return

    pred_class = result["predicted_class"]
    confidence = result["confidence"]
    pred_info = CLASS_INFO.get(pred_class, {"label": pred_class, "description": ""})

    col_img, col_res = st.columns([1, 1.2], gap="large")

    with col_img:
        st.subheader("Image fournie")
        st.image(raw_bytes, caption=uploaded_file.name, width="stretch")
        st.caption(
            f"Dimensions d'origine : `{orig_w} × {orig_h}` | Mode : `{orig_mode}` | "
            f"Taille : `{len(raw_bytes) / 1024:.1f} Ko`"
        )

        with st.expander("Voir l'image vue par le CNN (128×128, niveaux de gris)"):
            st.image(
                tensor[0, :, :, 0],
                caption=f"Entrée normalisée ({IMG_SIZE}×{IMG_SIZE}, 1 canal)",
                clamp=True,
                width=256,
            )

    with col_res:
        st.subheader("Résultat de la prédiction")
        if pred_class == "notumor":
            st.success(f"**Classe prédite : {pred_info['label']}**")
        else:
            st.info(f"**Classe prédite : {pred_info['label']}**")

        if pred_info["description"]:
            st.write(pred_info["description"])

        st.metric("Confiance du modèle", f"{confidence * 100:.2f} %")
        st.progress(min(max(confidence, 0.0), 1.0))

        st.subheader("Distribution des probabilités")
        df_probs = format_probabilities_table(result["probabilities"])
        st.bar_chart(df_probs, x="Classe", y="Probabilité (%)", horizontal=True, sort=False)
        st.dataframe(df_probs, width="stretch", hide_index=True)

        st.caption(f"Modèle utilisé : `{selected_model_path.name}`")


if __name__ == "__main__":
    main()

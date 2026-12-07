"""Architecture et compilation du modèle CNN pour BrainScan AI.

Définit un premier réseau de neurones convolutifs (Baseline CNN) léger,
adapté à des images IRM en niveaux de gris de taille 128 x 128 x 1
réparties en 4 classes (glioma, meningioma, notumor, pituitary).
"""

from tensorflow import keras
from tensorflow.keras import layers

from src.data_loader import IMG_SIZE

DEFAULT_INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 1)
DEFAULT_NUM_CLASSES = 4
DEFAULT_LEARNING_RATE = 1e-3


def build_baseline_cnn(
    input_shape=DEFAULT_INPUT_SHAPE,
    num_classes=DEFAULT_NUM_CLASSES,
    dropout_rate=0.3,
):
    """Construit un CNN de référence (Baseline) à 3 blocs convolutifs.

    Architecture :
        - 3 blocs Conv2D (32 -> 64 -> 128 filtres, noyau 3x3, ReLU) + MaxPooling2D
        - GlobalAveragePooling2D pour réduire fortement le nombre de paramètres
        - Couche dense intermédiaire (64 neurones, ReLU) + Dropout
        - Couche de sortie Softmax sur `num_classes` classes
    """
    if len(input_shape) != 3:
        raise ValueError("input_shape doit être un triplet (hauteur, largeur, canaux).")
    if num_classes < 2:
        raise ValueError("num_classes doit être supérieur ou égal à 2.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate doit être compris dans [0.0, 1.0[.")

    conv_filters = (32, 64, 128)
    model_layers = [layers.Input(shape=input_shape, name="entree_irm")]

    for idx, filters in enumerate(conv_filters, start=1):
        model_layers.append(
            layers.Conv2D(
                filters=filters,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name=f"conv_{idx}",
            )
        )
        model_layers.append(layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{idx}"))

    model_layers.extend(
        [
            layers.GlobalAveragePooling2D(name="global_avg_pool"),
            layers.Dense(64, activation="relu", name="dense_cachee"),
            layers.Dropout(dropout_rate, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="sortie_classes"),
        ]
    )

    return keras.Sequential(model_layers, name="brainscan_baseline_cnn")


def compile_model(model, learning_rate=DEFAULT_LEARNING_RATE):
    """Compile le modèle avec Adam et sparse_categorical_crossentropy.

    Utilise sparse_categorical_crossentropy car les labels fournis par
    src/data_loader.py sont des entiers (0, 1, 2, 3) et non des vecteurs one-hot.
    """
    if learning_rate <= 0:
        raise ValueError("learning_rate doit être strictement positif.")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

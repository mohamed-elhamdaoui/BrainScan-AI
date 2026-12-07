"""Architectures et compilation des modèles CNN pour BrainScan AI.

Contient :
    - build_baseline_cnn : premier CNN léger de référence (3 blocs Conv2D)
    - build_data_augmentation : augmentation active uniquement pendant l'entraînement
      (dont zoom asymétrique pour limiter le Shortcut Learning sur la forme)
    - build_improved_cnn : CNN enrichi (4 blocs Conv2D + BatchNormalization)
    - compile_model : compilation avec Adam et sparse_categorical_crossentropy
"""

from tensorflow import keras
from tensorflow.keras import layers

from src.data_loader import IMG_SIZE, SEED

DEFAULT_INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 1)
DEFAULT_NUM_CLASSES = 4
DEFAULT_LEARNING_RATE = 1e-3


def _validate_model_params(input_shape, num_classes, dropout_rate):
    """Vérifie la validité des hyperparamètres communs aux architectures CNN."""
    if len(input_shape) != 3:
        raise ValueError("input_shape doit être un triplet (hauteur, largeur, canaux).")
    if num_classes < 2:
        raise ValueError("num_classes doit être supérieur ou égal à 2.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate doit être compris dans [0.0, 1.0[.")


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
    _validate_model_params(input_shape, num_classes, dropout_rate)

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


def build_data_augmentation(seed=SEED):
    """Construit un bloc de Data Augmentation actif uniquement à l'entraînement.

    Le zoom indépendant en hauteur et en largeur modifie légèrement les proportions
    des images de toutes les classes afin de réduire le risque de Shortcut Learning
    lié au format non carré fréquent dans la classe `notumor`.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed, name="aug_flip_h"),
            layers.RandomRotation(
                factor=0.05,
                fill_mode="constant",
                fill_value=0.0,
                seed=seed,
                name="aug_rotation",
            ),
            layers.RandomZoom(
                height_factor=(-0.1, 0.1),
                width_factor=(-0.1, 0.1),
                fill_mode="constant",
                fill_value=0.0,
                seed=seed,
                name="aug_zoom_asym",
            ),
        ],
        name="data_augmentation",
    )


def build_improved_cnn(
    input_shape=DEFAULT_INPUT_SHAPE,
    num_classes=DEFAULT_NUM_CLASSES,
    dropout_rate=0.4,
    use_augmentation=True,
    seed=SEED,
):
    """Construit un CNN amélioré avec Data Augmentation et BatchNormalization.

    Architecture :
        - Bloc optionnel d'augmentation (actif uniquement lorsque training=True)
        - 4 blocs Conv2D (32 -> 64 -> 128 -> 256) + BatchNormalization + ReLU + MaxPooling2D
        - GlobalAveragePooling2D + Dense(128) + BatchNormalization + ReLU + Dropout
        - Couche de sortie Softmax sur `num_classes` classes
    """
    _validate_model_params(input_shape, num_classes, dropout_rate)

    conv_filters = (32, 64, 128, 256)
    model_layers = [layers.Input(shape=input_shape, name="entree_irm")]

    if use_augmentation:
        model_layers.append(build_data_augmentation(seed=seed))

    for idx, filters in enumerate(conv_filters, start=1):
        model_layers.extend(
            [
                layers.Conv2D(
                    filters=filters,
                    kernel_size=(3, 3),
                    padding="same",
                    use_bias=False,
                    name=f"conv_{idx}",
                ),
                layers.BatchNormalization(name=f"bn_{idx}"),
                layers.Activation("relu", name=f"relu_{idx}"),
                layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{idx}"),
            ]
        )

    model_layers.extend(
        [
            layers.GlobalAveragePooling2D(name="global_avg_pool"),
            layers.Dense(128, use_bias=False, name="dense_cachee"),
            layers.BatchNormalization(name="bn_dense"),
            layers.Activation("relu", name="relu_dense"),
            layers.Dropout(dropout_rate, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="sortie_classes"),
        ]
    )

    return keras.Sequential(model_layers, name="brainscan_improved_cnn")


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

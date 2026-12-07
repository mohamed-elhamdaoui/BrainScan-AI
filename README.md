# BrainScan AI — Brain MRI Classification

## 1. Présentation

BrainScan AI est un projet de Deep Learning visant à classifier des images IRM cérébrales à l'aide d'un réseau de neurones convolutifs (CNN).

Le projet utilise TensorFlow/Keras pour la modélisation, OpenCV pour le prétraitement des images et Streamlit pour créer une interface de démonstration.

Il s'inscrit dans un contexte pédagogique d'exploration de l'intelligence artificielle appliquée à l'imagerie médicale.

## 2. Objectifs

- Explorer et préparer un dataset d'images IRM cérébrales.
- Construire et entraîner un modèle CNN.
- Évaluer les performances du modèle avec des métriques de classification.
- Visualiser les résultats de l'entraînement et les erreurs de prédiction.
- Développer une interface Streamlit pour tester le modèle.

## 3. Technologies

- Python
- TensorFlow / Keras
- OpenCV
- NumPy et Pandas
- Matplotlib et Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Git et GitHub

## 4. Structure du projet

```text
BrainScan-AI/
├── app/                 # Interface Streamlit
├── data/                # Données locales, non versionnées
├── models/              # Modèles entraînés
├── notebooks/           # Exploration et entraînement
├── reports/             # Graphiques et résultats
├── src/                 # Fonctions et logique du projet
├── tests/               # Tests
├── .gitignore
├── README.md
└── requirements.txt
```

## 5. Installation et Tests

1. Activer l'environnement virtuel :
```powershell
.venv\Scripts\Activate.ps1
```

2. Installer les dépendances si nécessaire :
```powershell
pip install -r requirements.txt
```

3. Exécuter la suite de tests unitaires :
```powershell
pytest tests/ -v
```

## 6. Prétraitement et Préparation des Données

- **Dataset initial** : 7023 images réparties en 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`).
- **Détection des doublons** : 297 doublons exacts identifiés et exclus via le manifest (`reports/manifest.csv`). Le dataset retenu compte **6726 images**.
- **Canaux** : Conversion en 1 canal (niveaux de gris, `cv2.IMREAD_GRAYSCALE`) afin d'éliminer le biais « couleur ⇒ notumor » (116 images en couleur appartenaient toutes à `notumor`).
- **Dimensions** : Redimensionnement à $128 \times 128$ par étirement (`cv2.INTER_AREA`).
- **Normalisation** : Conversion des pixels en `float32` et mise à l'échelle dans $[0, 1]$ ($\div 255$).
- **Découpage sans fuite (Data Leakage Prevention)** :
  - Découpage par `group_id` (regroupant les quasi-doublons de la même coupe IRM) avec stratification par classe et graine fixe (`SEED = 42`).
  - **Train** : 4804 images (71.4 %)
  - **Validation** : 961 images (14.3 %)
  - **Test** : 961 images (14.3 %)
  - Zéro groupe partagé entre deux ensembles.

## 7. Utilisation

L'application permettra de charger une image IRM et d'obtenir la classe prédite par le modèle entraîné.
Les instructions de lancement seront ajoutées après le développement de l'interface Streamlit.

## 8. Limites

Ce projet est un prototype pédagogique. Les prédictions ne constituent pas un diagnostic médical et ne doivent pas être utilisées seules pour prendre une décision clinique.

## 9. État du projet

- **Jour 1 (Initialisation)** : Terminé.
- **Jour 2 (Exploration et préparation des données)** : Terminé (Manifest, Split, `src/data_loader.py` et tests unitaires validés).
- **Jour 3 (Construction et entraînement du CNN)** : Prochaine étape.
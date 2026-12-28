# Vision Lab — DINOv2, JEPA, détection et classification

Ce dépôt conserve les travaux existants autour de DINOv2, I-JEPA et de la classification. Il ajoute des pipelines reproductibles pour adapter des modèles préentraînés à deux domaines : **déchets** et **poissons**.

## Organisation

```text
.
├── DINOv2_Training.ipynb                 # Notebook historique conservé
├── efficientnet-waste.ipynb              # Notebook historique conservé
├── notebooks/
│   ├── 01_dataset_management.ipynb
│   ├── 02_yolo_waste_detection.ipynb
│   ├── 03_yolo_fish_detection.ipynb
│   ├── 04_waste_classification.ipynb
│   └── 05_fish_classification.ipynb
├── outils/
│   ├── data_loader.py                    # Outils historiques conservés
│   ├── evaluation.py
│   ├── ijepa.py
│   └── vision/
│       ├── datasets.py                   # Téléchargement, validation, splits
│       ├── train_yolo.py                 # Fine-tuning détection
│       ├── train_classifier.py           # Fine-tuning ConvNeXt/timm
│       ├── train_yolo_classifier.py      # Fine-tuning YOLO classification
│       ├── evaluate_yolo.py              # Évaluation sur val/test
│       ├── predict_yolo.py               # Inférence détection
│       └── predict_classifier.py         # Inférence classification
├── configs/
│   └── datasets.example.yaml
├── docs/
│   └── DATASETS.md
├── scripts/
│   └── run_vision_pipeline.ps1
├── tests/
│   └── test_vision_datasets.py
├── .github/workflows/
│   └── vision-ci.yml
└── requirements-vision.txt
```

## Deux tâches distinctes

### 1. Détection d'objets — déchets et poissons

Le pipeline utilise des poids YOLO préentraînés (par défaut `yolo11s.pt`) et les adapte à des annotations de boîtes englobantes. Les exports YOLO doivent fournir un `data.yaml`, les images et les fichiers labels.

- Déchets : détecter les catégories génériques disponibles dans le dataset public : Paper, Plastic, Glass, Metal, Cardboard, Battery, Organic, Other et Textile. La classe Metal n'est pas équivalente à Canette.
- Poissons : détecter les individus, éventuellement avec une classe par espèce si le volume et la qualité des annotations le permettent. Sinon, commencer par une classe générique `fish`, puis affiner.
- Configuration initiale : 960 px, batch automatique, AMP, AdamW, arrêt anticipé.
- Le modèle est préentraîné ; il ne s'agit pas d'un entraînement depuis zéro.

**Matériel :** YOLO11s à 960 px est un point de départ raisonnable pour une RTX 5080 16 Go. La taille de batch automatique doit être mesurée sur la machine. Tester ensuite YOLO11m si la mémoire le permet, et 1024/1280 px si les objets sont petits. Une résolution supérieure n'améliore pas automatiquement les résultats.

### 2. Classification d'images — déchets et poissons

Pour les déchets, le pipeline utilise un backbone préentraîné via timm (par défaut ConvNeXt-Tiny). Pour les poissons, un second pipeline fine-tune directement `yolo11s-cls.pt`, la variante classification de YOLO. Ainsi, les poissons disposent d'une chaîne cohérente YOLO détection + YOLO classification sur les crops. Pour le préentraînement de classification, privilégier OzFish (environ 80 000 crops, 70 familles, 507 espèces) et séparer les données par vidéo source ; le petit dataset Roboflow de 680 images reste un fallback.

Structure attendue :
```text
dataset/
├── train/
│   ├── classe_1/
│   └── classe_2/
├── val/
│   ├── classe_1/
│   └── classe_2/
└── test/
    ├── classe_1/
    └── classe_2/
```

La classification attribue une étiquette à une image entière ou à un crop. Pour plusieurs objets dans une scène, utiliser la détection, puis éventuellement classifier les crops.

## Installation Windows

1. Installer Python 3.10, 3.11 ou 3.12 et créer un environnement virtuel.
2. Installer une version PyTorch + torchvision compatible CUDA depuis [le sélecteur officiel PyTorch](https://pytorch.org/get-started/locally/). Ne pas installer une build CPU si l'objectif est d'entraîner sur GPU.
3. Installer les dépendances du dépôt :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-vision.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA indisponible')"
```

Si CUDA est indisponible, corriger l'installation PyTorch avant un entraînement long. Les versions exactes de PyTorch et CUDA dépendent du pilote installé.

## Orchestration Windows en une commande

Le script PowerShell regroupe les étapes de contrôle, téléchargement, audit, extraction des crops et entraînement. Il vérifie CUDA avant de lancer les entraînements et refuse par défaut de basculer silencieusement sur CPU :

```powershell
# Autoriser le script pour cette session PowerShell uniquement si nécessaire
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Vérifier Python / PyTorch / GPU
.\scripts\run_vision_pipeline.ps1 -Stage check

# Après configuration de ROBOFLOW_API_KEY
.\scripts\run_vision_pipeline.ps1 -Stage download

# Auditer les annotations et filtrer les poissons
.\scripts\run_vision_pipeline.ps1 -Stage audit

# Préparer les crops de classification
.\scripts\run_vision_pipeline.ps1 -Stage prepare

# Entraîner les détecteurs et les classifieurs
.\scripts\run_vision_pipeline.ps1 -Stage train-detection
.\scripts\run_vision_pipeline.ps1 -Stage train-classification

# Chaîne complète (téléchargement + audit + préparation + entraînements)
.\scripts\run_vision_pipeline.ps1 -Stage all
```

Le mode `all` lance des entraînements longs et télécharge plusieurs datasets. Il n'est pas nécessaire de l'utiliser avant d'avoir inspecté les rapports d'audit et vérifié que la configuration CUDA est correcte. Les sorties de préparation existantes ne sont pas écrasées automatiquement ; pour reconstruire un dataset filtré ou des crops, supprimez d'abord le dossier de sortie correspondant.

## Téléchargement et préparation des datasets

1. Copier `configs/datasets.example.yaml` en `configs/datasets.yaml`.
2. Ajouter les vrais identifiants Kaggle ou Roboflow et vérifier les conditions de licence et de redistribution.
3. Pour Roboflow, définir la clé hors du dépôt :

```powershell
$env:ROBOFLOW_API_KEY = "VOTRE_CLE"
```

4. Télécharger un dataset :

```powershell
python -m outils.vision.datasets download --dataset waste_detection
python -m outils.vision.datasets download --dataset fish_detection
python -m outils.vision.datasets download --dataset fish_detection_undp
python -m outils.vision.datasets download --dataset fish_species_detection
# ou lancer les 4 téléchargements configurés en une commande
python -m outils.vision.datasets download-all --continue-on-error
```

Les sources Roboflow publiques sont préconfigurées dans `configs/datasets.example.yaml`. Définissez `ROBOFLOW_API_KEY` avant le téléchargement. Les sources Kaggle restent prises en charge par l'outil si vous ajoutez vos propres entrées dans le YAML. Vérifiez toujours les licences et les conventions d'annotation avant de fusionner les datasets.

### Vérifier les annotations de détection

```powershell
python -m outils.vision.datasets validate-yolo --data data/detection/waste/data.yaml
python -m outils.vision.datasets validate-yolo --data data/detection/fish_brackish/data.yaml
python -m outils.vision.datasets audit-yolo --data data/detection/waste/data.yaml --output runs/datasets/waste_audit.json
python -m outils.vision.datasets audit-yolo --data data/detection/fish_brackish/data.yaml --output runs/datasets/fish_audit.json
python -m outils.vision.datasets preview-yolo --data data/detection/waste/data.yaml --split train --samples 12
python -m outils.vision.datasets filter-yolo-classes --data data/detection/fish_brackish/data.yaml --output data/detection/fish_brackish_fish_only --classes fish small_fish
```

### Créer les splits de classification

Le dossier source doit contenir un sous-dossier par classe. Les images originales sont copiées, jamais déplacées :

```powershell
python -m outils.vision.datasets split-classification --source data/classification/waste_raw --output data/classification/waste
python -m outils.vision.datasets split-classification --source data/classification/fish_raw --output data/classification/fish
```

**Précaution scientifique :** un split aléatoire par image peut provoquer une fuite de données si plusieurs images viennent de la même vidéo, plongée, caméra ou session. Dans ce cas, séparer les groupes par vidéo/site/session avant l'entraînement et contrôler les doublons/quasi-doublons.

## Évaluer et utiliser un détecteur YOLO

```powershell
python -m outils.vision.evaluate_yolo --weights runs/detect/waste_yolo11s/weights/best.pt --data data/detection/waste/data.yaml --split test
python -m outils.vision.predict_yolo --weights runs/detect/waste_yolo11s/weights/best.pt --source chemin/vers/image_ou_dossier --conf 0.25
```

L'évaluation indépendante produit les métriques précision, rappel, mAP50 et mAP50-95. L'inférence enregistre les images annotées dans `runs/predict/`.

## Entraînement YOLO

```powershell
python -m outils.vision.train_yolo --data data/detection/waste/data.yaml --weights yolo11s.pt --imgsz 960 --epochs 120 --batch -1 --name waste_yolo11s
python -m outils.vision.train_yolo --data data/detection/fish_brackish_fish_only/data.yaml --weights yolo11s.pt --imgsz 1024 --epochs 150 --batch -1 --name fish_yolo11s
```

Le premier lancement télécharge les poids préentraînés Ultralytics si nécessaire. Les métriques et poids sont enregistrés dans `runs/detect/`.


### Générer des datasets de classification depuis les annotations YOLO

Les mêmes images annotées peuvent aussi servir à la classification : chaque bounding box est extraite en crop et rangée dans le dossier de sa classe. Les splits train/val/test du dataset de détection sont conservés.

```powershell
python -m outils.vision.datasets export-yolo-crops --data data/detection/waste/data.yaml --output data/classification/waste_crops
python -m outils.vision.datasets export-yolo-crops --data data/detection/fish_brackish/data.yaml --output data/classification/fish_crops --classes fish small_fish
```

Consultez [docs/DATASETS.md](docs/DATASETS.md) pour les sources publiques recommandées, leurs classes, licences et limites de domaine. Le rapport `audit-yolo` vérifie les annotations, compte les objets par classe et signale les lignes ou boîtes invalides.


### Deuxième étape : fine-tuning sur les annotations locales

Le premier entraînement sur les données publiques fournit un modèle de départ. Dès que les images locales (Moroni, Comores, récifs locaux) sont annotées avec la même convention, relancez le script en donnant le checkpoint public comme `--weights` :

```powershell
python -m outils.vision.train_yolo --weights runs/detect/waste_yolo11s/weights/best.pt --data data/local/waste/data.yaml --imgsz 960 --epochs 80 --batch -1 --name waste_local_finetuned
python -m outils.vision.train_yolo --weights runs/detect/fish_yolo11s/weights/best.pt --data data/local/fish/data.yaml --imgsz 1024 --epochs 100 --batch -1 --name fish_local_finetuned
python -m outils.vision.train_yolo_classifier --weights runs/classify/fish_yolo11s_cls/weights/best.pt --data data/classification/fish_local_28species --imgsz 320 --epochs 80 --batch -1 --name fish_28species_local
python -m outils.vision.train_classifier --weights runs/classification/waste_convnext_tiny/best.pt --data data/classification/waste_local_5classes --model convnext_tiny --epochs 40 --batch 32 --imgsz 224 --output runs/classification/waste_local_finetuned
```

Le YAML local doit décrire les classes locales et les splits train/val (test recommandé). Si le nombre ou le sens des classes change, vérifiez les noms et annotations avant de lancer le fine-tuning ; la tête de détection doit correspondre à la nouvelle taxonomie.

Pour les classifieurs, fournissez directement vos propres dossiers `train/<classe>`, `val/<classe>`, `test/<classe>` à `--data`. Le classifieur ConvNeXt-Tiny (déchets) est initialisé avec des poids ImageNet, sa tête est apprise en premier, puis tout le réseau est dégelé ; le macro-F1 de validation sélectionne le meilleur checkpoint. L'option `--weights` permet ensuite de repartir du meilleur checkpoint public : si les cinq classes locales diffèrent des classes génériques, le backbone est transféré et la tête est réinitialisée proprement. Le classifieur YOLO (poissons) utilise les poids `yolo11s-cls.pt` préentraînés et valide le meilleur checkpoint sur le split test.

## Entraînement classification

```powershell
python -m outils.vision.train_classifier --data data/classification/waste_crops --model convnext_tiny --epochs 40 --batch 32 --output runs/classification/waste
python -m outils.vision.datasets prepare-ozfish --images data/ozfish/crops --metadata data/ozfish/metadata.csv --output data/classification/ozfish_families --label-level family --min-groups 3
python -m outils.vision.train_yolo_classifier --data data/classification/ozfish_families --weights yolo11s-cls.pt --imgsz 320 --epochs 60 --batch -1 --name fish_yolo11s_cls
```

Pour ConvNeXt, les poids sont enregistrés dans `best.pt` avec `metrics.json`, et le backbone est d'abord gelé puis dégelé ; le macro-F1 de validation sélectionne le meilleur checkpoint. Pour YOLO classification, le meilleur checkpoint est enregistré dans `runs/classify/<nom>/weights/best.pt` et évalué sur le split test. Le préparateur OzFish conserve les vidéos sources dans un seul split pour limiter la fuite de données entre images extraites d'une même séquence.

Pour prédire sur une image ou un dossier :

```powershell
python -m outils.vision.predict_classifier --weights runs/classification/waste/best.pt --source chemin/vers/images
python -m outils.vision.predict_yolo --weights runs/classify/fish_yolo11s_cls/weights/best.pt --source chemin/vers/images --imgsz 320
```

## Protocole expérimental recommandé

- Constituer un jeu de test indépendant, non utilisé pour choisir les hyperparamètres.
- Vérifier les annotations et documenter les classes, la provenance, les licences et les règles d'annotation.
- Comparer YOLO11n/s/m et plusieurs résolutions à protocole constant.
- Rapporter précision, rappel, mAP50 et mAP50-95 pour la détection ; accuracy, macro-F1, matrice de confusion et scores par classe pour la classification.
- Pour les poissons, commencer par détection générique si les annotations par espèce sont rares ; ne passer à la détection multi-espèces qu'avec suffisamment d'exemples par classe.
- Sauvegarder la configuration, la version du dataset, les seeds et les versions des bibliothèques pour chaque expérience.

## État et limites

Les modèles et notebooks historiques ne sont pas supprimés. Les nouveaux notebooks sont des points d'entrée guidés ; les cellules d'entraînement restent volontairement désactivées tant que les chemins et annotations ne sont pas vérifiés. Le dépôt ne contient pas les datasets ni les clés API.

Les tests statiques du code et la validation des notebooks doivent être effectués avant le premier entraînement réel. Les performances et la consommation VRAM doivent être mesurées sur la machine cible.

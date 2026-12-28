# Datasets de référence — déchets et poissons

Les sources ci-dessous sont des points de départ publics. Elles ne remplacent pas la constitution d'un jeu local Comores/Moroni. Avant un usage scientifique ou une redistribution, archiver la version téléchargée, la licence, la citation, les classes, les transformations et les éventuelles augmentations.

## Déchets — détection

**Waste Detection VIS — Jerberts Workspace**
- Source : https://universe.roboflow.com/jerberts-workspace/waste-detection-vis
- Workspace / projet : `jerberts-workspace/waste-detection-vis`
- Version configurée : 4 ; export YOLOv8.
- 12 366 images annoncées.
- Classes : `Paper`, `Plastic`, `Glass`, `Metal`, `Cardboard`, `Battery`, `Organic`, `Other`, `Textile`.
- Licence affichée : Public Domain sur la page du projet.
- Intérêt : présence de verre, organique et textile, ce qui rapproche davantage le jeu des catégories du projet.
- Limite : `Metal` ne signifie pas nécessairement `Canette`, et les classes `Paper`, `Cardboard`, `Battery`, `Other` ne doivent pas être forcées dans les cinq classes locales. Utiliser ce jeu comme préentraînement générique, puis fine-tuner sur des annotations locales explicitement harmonisées.

**TACO — Trash Annotations in Context (complément recommandé)**
- Source officielle : https://zenodo.org/records/3587843
- DOI : `10.5281/zenodo.3587843`
- Environ 1 500 images, avec annotations de segmentation d'instances COCO convertibles en boîtes.
- Licence : CC BY 4.0.
- Classes fines incluant notamment canettes, bouteilles en verre, plastiques et nombreux emballages.
- Limite : petit dataset et taxonomie hiérarchique ; certaines catégories locales (notamment textile et organique) ne sont pas couvertes de façon suffisante. Conserver les catégories originales tant qu'une table de correspondance validée n'a pas été définie.

## Poissons — détection générique sous-marine

**Brackish Underwater — Aalborg University**
- Source : https://universe.roboflow.com/brad-dwyer/brackish-underwater
- Workspace / projet : `brad-dwyer/brackish-underwater`
- Version configurée : 2 ; format export : YOLOv8
- 14 674 images au total, dont 12 444 avec objets annotés par boîtes.
- Classes : fish, small_fish, starfish, shrimp, jellyfish, crab.
- Licence annoncée : CC BY 4.0.
- Les images proviennent d'une caméra fixe dans le Limfjord au Danemark : c'est une source utile pour préentraîner/adapter un détecteur d'animaux marins, mais son domaine visuel est différent des récifs tropicaux comoriens.
- Pour un détecteur de poissons uniquement, le notebook 03 filtre les classes `fish` et `small_fish` et réindexe automatiquement les labels ; il ne mélange donc pas crabes, crevettes, méduses et étoiles de mer dans la cible poisson.

**Fish Detection — UNDP Annotate**
- Source : https://universe.roboflow.com/undp-annotate/fish-detection-vppw6
- Version configurée : 4 ; format YOLOv8 disponible.
- 7 092 images dans la version affichée, réparties en 6 084 train, 498 validation et 510 test.
- Licence annoncée : CC BY 4.0.
- À examiner avant fusion : vérifier les noms de classes, les doublons avec les autres jeux et la provenance des séquences.

**Fish species — dataset Makeml republié sur Roboflow**
- Source : https://universe.roboflow.com/farhan-rizky-rhomadon/fish-avasb
- 680 images, 13 familles taxonomiques, annotations de boîtes.
- Licence annoncée CC BY 4.0 sur la page du projet ; la page indique que les images sources sont du domaine public.
- Ce dataset est petit : utile pour un essai de détection par familles, mais insuffisant à lui seul pour garantir une bonne généralisation à 28 espèces.


## Poissons — classification fine-grained

**OzFish — Australian Institute of Marine Science, UWA et Curtin University**
- Source du dépôt et documentation : https://github.com/open-AIMS/ozfish
- Téléchargement des crops : https://storage.pawsey.org.au/public/m/FDFML/crops
- Métadonnées : https://storage.pawsey.org.au/public/m/FDFML/metadata
- Environ 80 000 crops de poissons, 45 000 annotations de boîtes, 70 familles, 200 genres et 507 espèces.
- Licence : Creative Commons Attribution 3.0 Australian.
- Les crops possèdent des métadonnées `file_name`, `family`, `genus`, `species`. Le dépôt ajoute `prepare-ozfish`, qui construit les dossiers ImageFolder en séparant strictement les vidéos sources entre train, validation et test.
- Recommandation : commencer au niveau `family` ou `genus` pour le préentraînement de classification, puis fine-tuner la tête sur les 28 espèces locales si les annotations le permettent. Le niveau `species` peut exclure les classes trop rares.
- Limite de domaine : images BRUVS australiennes, donc le transfert vers les récifs comoriens doit être mesuré sur un test local indépendant.

Exemple après téléchargement et extraction des crops et du CSV de métadonnées :

```powershell
python -m outils.vision.datasets prepare-ozfish --images data/ozfish/crops --metadata data/ozfish/metadata.csv --output data/classification/ozfish_families --label-level family --min-groups 3
```

## Recommandation d'expérimentation

1. Commencer par deux détecteurs distincts : déchets et animaux marins.
2. Pour les poissons, démarrer par une classe générique `fish` (ou `fish` + `small_fish`) sur Brackish ; ajouter ensuite les données UNDP et locales après vérification des conventions d'annotation.
3. Garder les classes taxonomiques détaillées pour une expérience séparée, avec un nombre d'images suffisant par classe.
4. Constituer un jeu de test local de Moroni/Comores non utilisé dans le fine-tuning, avec une séparation par vidéo/site/session.
5. Les datasets de détection peuvent fournir des crops annotés pour entraîner un classifieur. Le script `export-yolo-crops` conserve le split d'origine et place chaque crop dans le dossier de sa classe.
6. Ne jamais mélanger les datasets sans un tableau explicite de correspondance des classes et un audit des doublons.

## Citation Brackish

Pedersen, M., Haurum, J. B., Gade, R., Moeslund, T. B., & Madsen, N. (2019). *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility*. CVPR Workshops.

Pour les datasets Roboflow, conserver également la citation BibTeX fournie sur chaque page projet.

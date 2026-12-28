# Datasets de référence — déchets et poissons

Les sources ci-dessous sont des points de départ publics. Elles ne remplacent pas la constitution d'un jeu local Comores/Moroni. Avant un usage scientifique ou une redistribution, archiver la version téléchargée, la licence, la citation, les classes, les transformations et les éventuelles augmentations.

## Déchets — détection

**YOLO Waste Detection — Garbage computer vision**
- Source : https://universe.roboflow.com/garbage-computer-vision/yolo-waste-detection-ujoik-mormk
- Workspace / projet : `garbage-computer-vision/yolo-waste-detection-ujoik-mormk`
- Version configurée : 5 ; format export : YOLOv8
- Classes annoncées : `paper`, `plastic`, `metal`, `other`
- Page : 5 460 images affichées dans la vue d'ensemble, 13 104 images associées à la version 5 ; licence annoncée CC BY 4.0.
- Limite : cette taxonomie n'est pas identique aux cinq classes du projet de déchets (canette, organique, plastique, textile, verre). Il faudra harmoniser les classes ou entraîner d'abord un détecteur à 4 catégories génériques. Ne pas fusionner arbitrairement `metal` avec canette ni `other` avec organique.

La version 5 affiche aussi un modèle YOLOv11 et des résultats de modèle publiés par le contributeur ; ces résultats ne sont pas une garantie de performance sur les données locales. Le dépôt réentraîne les poids officiels préentraînés sur les annotations exportées, pas le modèle hébergé du contributeur.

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

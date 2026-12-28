from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import random
import shutil
from pathlib import Path

from PIL import Image
from typing import Any

import yaml
from sklearn.model_selection import GroupShuffleSplit, train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration introuvable : {path}. Copiez "
            "configs/datasets.example.yaml vers configs/datasets.yaml."
        )
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def download_dataset(config_path: str, dataset_key: str) -> Path:
    config = load_config(config_path)
    try:
        spec = config["downloads"][dataset_key]
    except KeyError as exc:
        raise KeyError(f"Dataset '{dataset_key}' absent de {config_path}.") from exc

    output = Path(spec["output_dir"]).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    provider = str(spec["provider"]).lower()

    if provider == "kaggle":
        slug = spec.get("dataset", "")
        if not slug or "YOUR_" in slug:
            raise ValueError(f"Renseignez un slug Kaggle valide pour '{dataset_key}'.")
        import kagglehub

        # kagglehub télécharge dans son cache et renvoie le chemin effectif.
        downloaded = Path(kagglehub.dataset_download(slug))
        if output.exists() and any(output.iterdir()):
            print(f"Destination déjà renseignée, aucun écrasement : {output}")
            return output
        output.mkdir(parents=True, exist_ok=True)
        for item in downloaded.iterdir():
            destination = output / item.name
            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)
        print(f"Dataset Kaggle copié vers : {output}")
        return output

    if provider == "roboflow":
        required = ("workspace", "project", "version")
        missing = [
            key for key in required
            if not spec.get(key) or "YOUR_" in str(spec[key])
        ]
        if missing:
            raise ValueError(
                f"Renseignez {', '.join(missing)} pour '{dataset_key}'."
            )
        api_key = os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Définissez ROBOFLOW_API_KEY dans l'environnement Windows."
            )
        from roboflow import Roboflow

        rf = Roboflow(api_key=api_key)
        project = rf.workspace(spec["workspace"]).project(spec["project"])
        version = project.version(int(spec["version"]))
        result = version.download(
            spec.get("format", "yolov8"), location=str(output)
        )
        location = Path(getattr(result, "location", output))
        print(f"Dataset Roboflow téléchargé : {location}")
        return location

    raise ValueError(
        f"Provider non pris en charge : {provider}. Utilisez 'kaggle' ou 'roboflow'."
    )


def validate_yolo_dataset(data_yaml: str | Path) -> dict[str, Any]:
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Fichier dataset YAML introuvable : {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}

    names = cfg.get("names")
    if isinstance(names, list):
        names = {i: str(name) for i, name in enumerate(names)}
    elif isinstance(names, dict):
        try:
            names = {int(key): str(value) for key, value in names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("Les identifiants de classes dans 'names' doivent être entiers.") from exc
    if not isinstance(names, dict) or not names:
        raise ValueError(
            "Le YAML YOLO doit déclarer 'names' sous forme de liste ou dictionnaire."
        )
    if int(cfg.get("nc", len(names))) != len(names):
        raise ValueError("Incohérence entre nc et names dans le YAML.")
    if sorted(names) != list(range(len(names))):
        raise ValueError(
            "Les identifiants de classes YOLO doivent être contigus de 0 à nc-1."
        )

    dataset_root = Path(cfg.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()
    for split in ("train", "val", "test"):
        if split in ("train", "val") and not cfg.get(split):
            raise ValueError(f"Le YAML YOLO ne définit pas le split obligatoire '{split}'.")
        if not cfg.get(split):
            continue
        values = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
        for value in values:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = (dataset_root / candidate).resolve()
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Chemin '{split}' introuvable : {candidate}"
                )
    return {"yaml": str(yaml_path), "nc": len(names), "names": names}


def prepare_classification_splits(
    source_dir: str | Path,
    output_dir: str | Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    """Crée train/val/test depuis source/classe/image, sans déplacer les originaux."""
    source, output = Path(source_dir), Path(output_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Dossier source introuvable : {source}")
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("val_size et test_size doivent être > 0 et leur somme < 1.")
    if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("Le dossier de sortie ne doit pas être dans le dossier source.")

    classes = sorted(
        p for p in source.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    if len(classes) < 2:
        raise ValueError(
            "Le dossier source doit contenir au moins deux sous-dossiers de classes."
        )

    counts = {"train": 0, "val": 0, "test": 0}
    for class_dir in classes:
        images = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < 3:
            raise ValueError(
                f"Classe '{class_dir.name}' : au moins 3 images sont nécessaires."
            )
        train_files, holdout = train_test_split(
            images, test_size=val_size + test_size, random_state=seed
        )
        relative_test = test_size / (val_size + test_size)
        val_files, test_files = train_test_split(
            holdout, test_size=relative_test, random_state=seed
        )
        for split, subset in (
            ("train", train_files), ("val", val_files), ("test", test_files)
        ):
            destination = output / split / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            for index, src in enumerate(subset):
                dst = destination / f"{src.stem}_{index:06d}{src.suffix.lower()}"
                shutil.copy2(src, dst)
                counts[split] += 1

    print("Répartition :", counts)
    print(f"Classes : {[p.name for p in classes]}")
    print(
        "Attention : rechercher les doublons et séparer par vidéo/site/session "
        "lorsque plusieurs images proviennent d'une même source."
    )
    return counts



def export_yolo_crops(
    data_yaml: str | Path,
    output_dir: str | Path,
    min_box_size: int = 12,
    include_classes: list[str] | None = None,
) -> dict[str, int]:
    """Extrait les boîtes YOLO en crops ImageFolder tout en conservant train/val/test."""
    info = validate_yolo_dataset(data_yaml)
    yaml_path = Path(info["yaml"])
    with yaml_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    output = Path(output_dir).resolve()
    if output == root:
        raise ValueError("Le dossier de crops ne peut pas être la racine du dataset source.")

    raw_names = cfg["names"]
    names = (
        {int(key): str(value) for key, value in raw_names.items()}
        if isinstance(raw_names, dict)
        else {index: str(value) for index, value in enumerate(raw_names)}
    )
    counts = {"train": 0, "val": 0, "test": 0, "missing_labels": 0, "invalid_boxes": 0}

    for split in ("train", "val", "test"):
        split_value = cfg.get(split)
        if not split_value:
            continue
        image_dirs = split_value if isinstance(split_value, list) else [split_value]
        for image_dir_value in image_dirs:
            image_dir = Path(image_dir_value)
            if not image_dir.is_absolute():
                image_dir = (root / image_dir).resolve()
            if not image_dir.is_dir():
                raise ValueError(
                    f"Export crops : le split '{split}' doit être un dossier d'images, "
                    f"pas un fichier/liste : {image_dir}"
                )
            if output == image_dir or image_dir in output.parents or output in image_dir.parents:
                raise ValueError(
                    "Le dossier de crops doit être séparé des dossiers d'images source : "
                    f"{image_dir}"
                )
            parts = list(image_dir.parts)
            if "images" in parts:
                parts[parts.index("images")] = "labels"
                label_dir = Path(*parts)
            else:
                label_dir = image_dir.parent / "labels"

            for image_path in sorted(
                p for p in image_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ):
                label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
                if not label_path.is_file():
                    counts["missing_labels"] += 1
                    continue
                try:
                    with Image.open(image_path) as source_image:
                        image = source_image.convert("RGB")
                        width, height = image.size
                        rows = label_path.read_text(encoding="utf-8").splitlines()
                        for index, row in enumerate(rows):
                            values = row.strip().split()
                            if len(values) != 5:
                                counts["invalid_boxes"] += 1
                                continue
                            class_id = int(float(values[0]))
                            if class_id not in names:
                                counts["invalid_boxes"] += 1
                                continue
                            if include_classes and names[class_id] not in include_classes:
                                continue
                            xc, yc, bw, bh = map(float, values[1:])
                            x1 = max(0, int((xc - bw / 2) * width))
                            y1 = max(0, int((yc - bh / 2) * height))
                            x2 = min(width, int((xc + bw / 2) * width))
                            y2 = min(height, int((yc + bh / 2) * height))
                            if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
                                counts["invalid_boxes"] += 1
                                continue
                            crop = image.crop((x1, y1, x2, y2))
                            class_dir = output / split / names[class_id]
                            class_dir.mkdir(parents=True, exist_ok=True)
                            digest = hashlib.sha1(
                                str(image_path.resolve()).encode("utf-8")
                            ).hexdigest()[:12]
                            crop.save(
                                class_dir / f"{digest}_{index:04d}.jpg",
                                quality=95,
                            )
                            counts[split] += 1
                except (OSError, ValueError) as exc:
                    print(f"Image ignorée ({image_path}) : {exc}")

    print("Crops exportés :", counts)
    print(
        "Les splits source sont conservés : un crop ne passe donc pas de train "
        "à test. Vérifiez toutefois les séquences/vidéos communes entre splits."
    )
    return counts



def filter_yolo_dataset_classes(
    data_yaml: str | Path,
    output_dir: str | Path,
    include_classes: list[str],
) -> Path:
    """Copie un dataset YOLO en ne gardant que les classes demandées et réindexe les labels."""
    if not include_classes:
        raise ValueError("Indiquez au moins une classe à conserver.")
    info = validate_yolo_dataset(data_yaml)
    yaml_path = Path(info["yaml"])
    with yaml_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    raw_names = cfg["names"]
    names = (
        {int(key): str(value) for key, value in raw_names.items()}
        if isinstance(raw_names, dict)
        else {index: str(value) for index, value in enumerate(raw_names)}
    )
    missing = [name for name in include_classes if name not in names.values()]
    if missing:
        raise ValueError(
            f"Classes inconnues : {missing}. Classes disponibles : {list(names.values())}"
        )
    selected_ids = {old_id: new_id for new_id, name in enumerate(include_classes)
                    for old_id, old_name in names.items() if old_name == name}
    output = Path(output_dir).resolve()
    if output == root:
        raise ValueError("Le dossier de sortie doit être distinct du dataset source.")
    summary = {}

    for split in ("train", "val", "test"):
        split_value = cfg.get(split)
        if not split_value:
            continue
        image_dirs = split_value if isinstance(split_value, list) else [split_value]
        copied = 0
        for image_dir_value in image_dirs:
            image_dir = Path(image_dir_value)
            if not image_dir.is_absolute():
                image_dir = (root / image_dir).resolve()
            if not image_dir.is_dir():
                raise ValueError(f"Le split '{split}' doit être un dossier : {image_dir}")
            if output == image_dir or image_dir in output.parents or output in image_dir.parents:
                raise ValueError(
                    "Le dossier filtré ne doit pas être créé à l'intérieur "
                    f"du dossier d'images source : {image_dir}"
                )
            parts = list(image_dir.parts)
            if "images" in parts:
                parts[parts.index("images")] = "labels"
                label_dir = Path(*parts)
            else:
                label_dir = image_dir.parent / "labels"
            target_images = output / split / "images"
            target_labels = output / split / "labels"
            target_images.mkdir(parents=True, exist_ok=True)
            target_labels.mkdir(parents=True, exist_ok=True)

            for image_path in sorted(
                p for p in image_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ):
                label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
                if not label_path.is_file():
                    continue
                filtered = []
                for row in label_path.read_text(encoding="utf-8").splitlines():
                    values = row.strip().split()
                    if len(values) != 5:
                        continue
                    try:
                        old_id = int(float(values[0]))
                    except ValueError:
                        continue
                    if old_id in selected_ids:
                        values[0] = str(selected_ids[old_id])
                        filtered.append(" ".join(values))
                if not filtered:
                    continue
                digest = hashlib.sha1(
                    str(image_path.resolve()).encode("utf-8")
                ).hexdigest()[:12]
                target_name = f"{digest}{image_path.suffix.lower()}"
                shutil.copy2(image_path, target_images / target_name)
                (target_labels / f"{digest}.txt").write_text(
                    "\n".join(filtered) + "\n", encoding="utf-8"
                )
                copied += 1
        summary[split] = copied

    if summary.get("train", 0) == 0 or summary.get("val", 0) == 0:
        raise ValueError(
            f"Le filtrage ne laisse pas d'images suffisantes en train/val : {summary}"
        )
    new_config = {
        "path": str(output),
        "train": "train/images",
        "val": "val/images",
        "names": list(include_classes),
        "nc": len(include_classes),
    }
    if summary.get("test", 0):
        new_config["test"] = "test/images"
    output_yaml = output / "data.yaml"
    output_yaml.write_text(
        yaml.safe_dump(new_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Dataset filtré : {summary} -> {output_yaml}")
    return output_yaml





def visualize_yolo_samples(
    data_yaml: str | Path,
    split: str = "train",
    num_images: int = 12,
    seed: int = 42,
):
    """Affiche une grille d'images annotées pour inspection visuelle des boîtes."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split doit être train, val ou test.")
    if num_images < 1:
        raise ValueError("num_images doit être >= 1.")
    info = validate_yolo_dataset(data_yaml)
    yaml_path = Path(info["yaml"])
    with yaml_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    if not cfg.get(split):
        raise ValueError(f"Le dataset ne définit pas de split '{split}'.")
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    split_value = cfg[split]
    image_dirs = split_value if isinstance(split_value, list) else [split_value]
    candidates = []
    for value in image_dirs:
        image_dir = Path(value)
        if not image_dir.is_absolute():
            image_dir = (root / image_dir).resolve()
        if not image_dir.is_dir():
            raise ValueError(f"Le split '{split}' doit être un dossier : {image_dir}")
        parts = list(image_dir.parts)
        if "images" in parts:
            parts[parts.index("images")] = "labels"
            label_dir = Path(*parts)
        else:
            label_dir = image_dir.parent / "labels"
        for image_path in image_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
                if label_path.is_file() and label_path.stat().st_size > 0:
                    candidates.append((image_path, label_path))
    if not candidates:
        raise ValueError(f"Aucune image annotée trouvée dans le split '{split}'.")
    random.Random(seed).shuffle(candidates)
    selected = candidates[:num_images]

    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from PIL import ImageDraw

    columns = min(3, len(selected))
    rows = math.ceil(len(selected) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 4.5 * rows))
    axes = [axes] if not hasattr(axes, "flat") else list(axes.flat)
    palette = colormaps["tab10"]
    names = info["names"]

    for axis, (image_path, label_path) in zip(axes, selected):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for row in label_path.read_text(encoding="utf-8").splitlines():
            values = row.strip().split()
            if len(values) != 5:
                continue
            try:
                class_id = int(float(values[0]))
                xc, yc, box_w, box_h = map(float, values[1:])
            except ValueError:
                continue
            if class_id not in names:
                continue
            x1 = int((xc - box_w / 2) * width)
            y1 = int((yc - box_h / 2) * height)
            x2 = int((xc + box_w / 2) * width)
            y2 = int((yc + box_h / 2) * height)
            color = tuple(int(channel * 255) for channel in palette(class_id % 10)[:3])
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, width // 500))
            draw.text((max(0, x1), max(0, y1 - 12)), str(names[class_id]), fill=color)
        axis.imshow(image)
        axis.set_title(image_path.name, fontsize=8)
        axis.axis("off")

    for axis in axes[len(selected):]:
        axis.axis("off")
    figure.suptitle(f"Inspection visuelle YOLO — {split}", fontsize=14)
    figure.tight_layout()
    plt.show()
    return figure


def prepare_ozfish_classification(
    image_dir: str | Path,
    metadata_csv: str | Path,
    output_dir: str | Path,
    label_level: str = "family",
    min_groups_per_class: int = 3,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Prépare OzFish en ImageFolder avec séparation stricte par vidéo source."""
    if label_level not in {"family", "genus", "species"}:
        raise ValueError("label_level doit être family, genus ou species.")
    if min_groups_per_class < 3:
        raise ValueError("min_groups_per_class doit être >= 3.")
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("val_size et test_size doivent être > 0 et leur somme < 1.")

    image_root = Path(image_dir).resolve()
    metadata_path = Path(metadata_csv).resolve()
    output = Path(output_dir).resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"Dossier d'images OzFish introuvable : {image_root}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Métadonnées OzFish introuvables : {metadata_path}")
    if output == image_root or image_root in output.parents:
        raise ValueError("Le dossier de sortie ne doit pas être dans les images source.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide : {output}. "
            "Supprimez-le explicitement avant de reconstruire les splits."
        )

    records = []
    missing_images = 0
    image_index = {
        item.name: item for item in image_root.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    }
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"file_name", label_level}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"CSV OzFish : colonnes requises {sorted(required)}, "
                f"colonnes présentes {reader.fieldnames}."
            )
        for row in reader:
            filename = Path(str(row.get("file_name", "")).strip()).name
            label = str(row.get(label_level, "")).strip()
            if not filename or not label or label.lower() in {"nan", "none", "unknown"}:
                continue
            image_path = image_index.get(filename)
            if image_path is None:
                missing_images += 1
                continue
            match = re.match(r"^(.*?\.avi)\.", filename, flags=re.IGNORECASE)
            group = match.group(1).lower() if match else Path(filename).stem.split(".")[0].lower()
            safe_label = re.sub(r'[<>:"/\\|?*]+', "_", label).strip(" .")
            if safe_label:
                records.append({
                    "filename": filename, "label": safe_label,
                    "group": group, "source": image_path,
                })

    if not records:
        raise ValueError("Aucune image OzFish trouvée à partir du CSV et du dossier indiqué.")

    unique = {(record["filename"], record["label"]): record for record in records}
    records = list(unique.values())
    group_counts: dict[str, set[str]] = {}
    for record in records:
        group_counts.setdefault(record["label"], set()).add(record["group"])
    eligible = {
        label for label, groups in group_counts.items()
        if len(groups) >= min_groups_per_class
    }
    dropped = {
        label: len(groups) for label, groups in group_counts.items()
        if label not in eligible
    }
    records = [record for record in records if record["label"] in eligible]
    classes = sorted(eligible)
    if len(classes) < 2:
        raise ValueError(
            "Moins de deux classes ont assez de vidéos indépendantes. "
            f"Groupes par classe : { {k: len(v) for k, v in group_counts.items()} }"
        )

    groups = [record["group"] for record in records]
    labels = [record["label"] for record in records]
    indices = list(range(len(records)))
    best = None
    best_score = float("inf")
    holdout_ratio = val_size + test_size
    test_relative = test_size / holdout_ratio

    for attempt in range(256):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=holdout_ratio, random_state=seed + attempt
        )
        train_idx, holdout_idx = next(splitter.split(indices, labels, groups))
        holdout_groups = [groups[index] for index in holdout_idx]
        second = GroupShuffleSplit(
            n_splits=1, test_size=test_relative, random_state=seed + 1000 + attempt
        )
        val_rel, test_rel = next(
            second.split(
                holdout_idx,
                [labels[index] for index in holdout_idx],
                holdout_groups,
            )
        )
        split_indices = {
            "train": train_idx,
            "val": [holdout_idx[index] for index in val_rel],
            "test": [holdout_idx[index] for index in test_rel],
        }
        class_counts = {
            split: {
                label: sum(labels[index] == label for index in subset)
                for label in classes
            }
            for split, subset in split_indices.items()
        }
        if any(
            count == 0
            for split_counts in class_counts.values()
            for count in split_counts.values()
        ):
            continue
        score = 0.0
        for label in classes:
            total = sum(labels[index] == label for index in indices)
            for split, ratio in (
                ("train", 1.0 - holdout_ratio),
                ("val", val_size),
                ("test", test_size),
            ):
                score += abs(class_counts[split][label] / total - ratio)
        if score < best_score:
            best_score, best = score, split_indices
        if score < 0.05:
            break

    if best is None:
        raise ValueError(
            "Impossible de créer des splits groupés où chaque classe apparaît "
            "dans train/val/test. Augmentez les données ou regroupez les classes rares."
        )

    output.mkdir(parents=True, exist_ok=True)
    counts = {split: 0 for split in ("train", "val", "test")}
    split_groups = {}
    for split, subset in best.items():
        split_groups[split] = sorted({groups[index] for index in subset})
        for index in subset:
            record = records[index]
            destination = output / split / record["label"] / record["filename"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["source"], destination)
            counts[split] += 1

    summary = {
        "label_level": label_level,
        "classes": classes,
        "counts": counts,
        "class_counts": {
            split: {
                label: sum(
                    1 for item in (output / split / label).glob("*")
                    if item.is_file()
                )
                for label in classes
            }
            for split in ("train", "val", "test")
        },
        "video_groups": split_groups,
        "dropped_classes": dropped,
        "missing_images_in_source": missing_images,
        "split_seed": seed,
    }
    (output / "ozfish_split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def audit_yolo_dataset(data_yaml: str | Path, output_json: str | Path | None = None) -> dict[str, Any]:
    """Audite les images et labels YOLO : fichiers manquants, classes et boîtes invalides."""
    info = validate_yolo_dataset(data_yaml)
    yaml_path = Path(info["yaml"])
    with yaml_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    names = info["names"]
    report: dict[str, Any] = {
        "yaml": str(yaml_path),
        "classes": {str(class_id): str(name) for class_id, name in names.items()},
        "splits": {},
        "totals": {
            "images": 0, "images_with_labels": 0, "images_without_labels": 0,
            "objects": 0, "invalid_rows": 0, "invalid_boxes": 0,
        },
    }

    for split in ("train", "val", "test"):
        split_value = cfg.get(split)
        if not split_value:
            continue
        image_dirs = split_value if isinstance(split_value, list) else [split_value]
        split_report = {
            "images": 0, "images_with_labels": 0, "images_without_labels": 0,
            "objects": 0, "invalid_rows": 0, "invalid_boxes": 0,
            "class_objects": {str(name): 0 for name in names.values()},
            "examples": [],
        }
        for value in image_dirs:
            image_dir = Path(value)
            if not image_dir.is_absolute():
                image_dir = (root / image_dir).resolve()
            if not image_dir.is_dir():
                raise ValueError(
                    f"Audit YOLO : le split '{split}' doit être un dossier d'images : {image_dir}"
                )
            parts = list(image_dir.parts)
            if "images" in parts:
                parts[parts.index("images")] = "labels"
                label_dir = Path(*parts)
            else:
                label_dir = image_dir.parent / "labels"

            for image_path in sorted(
                item for item in image_dir.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            ):
                split_report["images"] += 1
                label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
                if not label_path.is_file():
                    split_report["images_without_labels"] += 1
                    continue
                split_report["images_with_labels"] += 1
                for line_number, row in enumerate(
                    label_path.read_text(encoding="utf-8").splitlines(), start=1
                ):
                    values = row.strip().split()
                    if len(values) != 5:
                        split_report["invalid_rows"] += 1
                        if len(split_report["examples"]) < 20:
                            split_report["examples"].append(
                                f"{label_path}:{line_number}: expected 5 values"
                            )
                        continue
                    try:
                        class_value = float(values[0])
                        coords = [float(value) for value in values[1:]]
                        if not math.isfinite(class_value) or not class_value.is_integer():
                            raise ValueError("invalid class id")
                        class_id = int(class_value)
                    except ValueError:
                        split_report["invalid_rows"] += 1
                        if len(split_report["examples"]) < 20:
                            split_report["examples"].append(
                                f"{label_path}:{line_number}: non-numeric values"
                            )
                        continue
                    if class_id not in names:
                        split_report["invalid_rows"] += 1
                        if len(split_report["examples"]) < 20:
                            split_report["examples"].append(
                                f"{label_path}:{line_number}: unknown class {class_id}"
                            )
                        continue
                    xc, yc, width, height = coords
                    if (
                        not all(math.isfinite(value) for value in coords)
                        or width <= 0 or height <= 0
                        or not (0 <= xc <= 1 and 0 <= yc <= 1)
                        or not (0 < width <= 1 and 0 < height <= 1)
                        or xc - width / 2 < -1e-6 or yc - height / 2 < -1e-6
                        or xc + width / 2 > 1 + 1e-6
                        or yc + height / 2 > 1 + 1e-6
                    ):
                        split_report["invalid_boxes"] += 1
                        if len(split_report["examples"]) < 20:
                            split_report["examples"].append(
                                f"{label_path}:{line_number}: box outside image or invalid"
                            )
                        continue
                    split_report["objects"] += 1
                    split_report["class_objects"][str(names[class_id])] += 1

        for key in (
            "images", "images_with_labels", "images_without_labels",
            "objects", "invalid_rows", "invalid_boxes",
        ):
            report["totals"][key] += split_report[key]
        report["splits"][split] = split_report

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report["output_json"] = str(output_path.resolve())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Téléchargement et préparation des datasets."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    download.add_argument("--config", default="configs/datasets.yaml")
    download.add_argument("--dataset", required=True)
    download_all = sub.add_parser("download-all")
    download_all.add_argument("--config", default="configs/datasets.yaml")
    download_all.add_argument(
        "--datasets", nargs="+",
        default=["waste_detection", "fish_detection", "fish_detection_undp", "fish_species_detection"],
    )
    download_all.add_argument(
        "--continue-on-error", action="store_true",
        help="Continuer les autres téléchargements si une source échoue.",
    )
    ozfish = sub.add_parser("prepare-ozfish")
    ozfish.add_argument("--images", required=True)
    ozfish.add_argument("--metadata", required=True)
    ozfish.add_argument("--output", required=True)
    ozfish.add_argument("--label-level", choices=["family", "genus", "species"], default="family")
    ozfish.add_argument("--min-groups", type=int, default=3)
    ozfish.add_argument("--val", type=float, default=0.15)
    ozfish.add_argument("--test", type=float, default=0.15)
    ozfish.add_argument("--seed", type=int, default=42)
    split = sub.add_parser("split-classification")
    split.add_argument("--source", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--val", type=float, default=0.15)
    split.add_argument("--test", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=42)
    validate = sub.add_parser("validate-yolo")
    validate.add_argument("--data", required=True)
    audit = sub.add_parser("audit-yolo")
    audit.add_argument("--data", required=True)
    audit.add_argument("--output", default="runs/datasets/audit.json")
    preview = sub.add_parser("preview-yolo")
    preview.add_argument("--data", required=True)
    preview.add_argument("--split", choices=["train", "val", "test"], default="train")
    preview.add_argument("--samples", type=int, default=12)
    preview.add_argument("--seed", type=int, default=42)
    crops = sub.add_parser("export-yolo-crops")
    crops.add_argument("--data", required=True)
    crops.add_argument("--output", required=True)
    crops.add_argument("--min-box-size", type=int, default=12)
    crops.add_argument("--classes", nargs="+", default=None, help="Noms des classes à extraire (facultatif).")
    filter_classes = sub.add_parser("filter-yolo-classes")
    filter_classes.add_argument("--data", required=True)
    filter_classes.add_argument("--output", required=True)
    filter_classes.add_argument("--classes", nargs="+", required=True)
    args = parser.parse_args()

    if args.command == "download":
        download_dataset(args.config, args.dataset)
    elif args.command == "download-all":
        results = {}
        for dataset_key in args.datasets:
            try:
                results[dataset_key] = {
                    "status": "downloaded",
                    "path": str(download_dataset(args.config, dataset_key)),
                }
            except Exception as exc:
                results[dataset_key] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"Échec {dataset_key}: {exc}")
                if not args.continue_on_error:
                    break
        print(json.dumps(results, indent=2, ensure_ascii=False))
        if any(item["status"] == "failed" for item in results.values()):
            raise SystemExit(1)
    elif args.command == "prepare-ozfish":
        prepare_ozfish_classification(
            args.images, args.metadata, args.output, args.label_level,
            args.min_groups, args.val, args.test, args.seed
        )
    elif args.command == "split-classification":
        prepare_classification_splits(
            args.source, args.output, args.val, args.test, args.seed
        )
    elif args.command == "validate-yolo":
        print(validate_yolo_dataset(args.data))
    elif args.command == "audit-yolo":
        print(json.dumps(
            audit_yolo_dataset(args.data, args.output),
            indent=2, ensure_ascii=False
        ))
    elif args.command == "preview-yolo":
        visualize_yolo_samples(args.data, args.split, args.samples, args.seed)
    elif args.command == "export-yolo-crops":
        print(export_yolo_crops(args.data, args.output, args.min_box_size, args.classes))
    else:
        print(filter_yolo_dataset_classes(args.data, args.output, args.classes))


if __name__ == "__main__":
    main()

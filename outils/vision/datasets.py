from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import train_test_split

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
        names = {i: name for i, name in enumerate(names)}
    if not isinstance(names, dict) or not names:
        raise ValueError(
            "Le YAML YOLO doit déclarer 'names' sous forme de liste ou dictionnaire."
        )
    if int(cfg.get("nc", len(names))) != len(names):
        raise ValueError("Incohérence entre nc et names dans le YAML.")

    dataset_root = Path(cfg.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()
    for split in ("train", "val"):
        if not cfg.get(split):
            raise ValueError(f"Le YAML YOLO ne définit pas le split obligatoire '{split}'.")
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Téléchargement et préparation des datasets."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    download.add_argument("--config", default="configs/datasets.yaml")
    download.add_argument("--dataset", required=True)
    split = sub.add_parser("split-classification")
    split.add_argument("--source", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--val", type=float, default=0.15)
    split.add_argument("--test", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=42)
    validate = sub.add_parser("validate-yolo")
    validate.add_argument("--data", required=True)
    args = parser.parse_args()

    if args.command == "download":
        download_dataset(args.config, args.dataset)
    elif args.command == "split-classification":
        prepare_classification_splits(
            args.source, args.output, args.val, args.test, args.seed
        )
    else:
        print(validate_yolo_dataset(args.data))


if __name__ == "__main__":
    main()

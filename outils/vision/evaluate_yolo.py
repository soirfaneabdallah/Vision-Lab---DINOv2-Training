from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

import torch
from ultralytics import YOLO

from .datasets import validate_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluation indépendante d'un détecteur YOLO."
    )
    parser.add_argument("--weights", required=True, help="Chemin vers best.pt.")
    parser.add_argument("--data", required=True, help="data.yaml du dataset.")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs/evaluation")
    parser.add_argument("--name", default="yolo_test")
    args = parser.parse_args()

    info = validate_yolo_dataset(args.data)
    with Path(info["yaml"]).open("r", encoding="utf-8") as stream:
        dataset_config = yaml.safe_load(stream) or {}
    if not dataset_config.get(args.split):
        raise ValueError(
            f"Le dataset ne définit pas de split '{args.split}'. "
            "Ajoutez un split test indépendant ou utilisez --split val."
        )
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    model_path = Path(args.weights)
    if not model_path.is_file():
        raise FileNotFoundError(f"Poids introuvables : {model_path}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=info["yaml"],
        split=args.split,
        imgsz=args.imgsz,
        device=device,
        plots=True,
        save_json=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    summary = {
        "weights": str(model_path.resolve()),
        "dataset": info["yaml"],
        "split": args.split,
        "classes": info["names"],
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    output_dir = Path(args.project) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prédiction YOLO sur image, dossier ou vidéo."
    )
    parser.add_argument("--weights", required=True, help="Chemin vers best.pt.")
    parser.add_argument("--source", required=True, help="Image, dossier ou vidéo.")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="custom")
    args = parser.parse_args()

    weights = Path(args.weights)
    source = Path(args.source)
    if not weights.is_file():
        raise FileNotFoundError(f"Poids introuvables : {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")
    if not 0.0 < args.conf < 1.0 or not 0.0 < args.iou < 1.0:
        parser.error("--conf et --iou doivent être compris strictement entre 0 et 1.")

    device = "0" if args.device == "auto" else args.device
    model = YOLO(str(weights))
    model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()

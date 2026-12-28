from __future__ import annotations

import argparse

import torch
from ultralytics import YOLO

from .datasets import validate_yolo_dataset


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def train(args: argparse.Namespace) -> None:
    info = validate_yolo_dataset(args.data)
    device = choose_device(args.device)
    if device == "cpu":
        print("AVERTISSEMENT : CUDA indisponible. L'entraînement sera nettement plus lent.")
    else:
        print(f"GPU détecté : {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM totale : "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} Gio"
        )
    print(f"Classes ({info['nc']}) : {info['names']}")

    # YOLO11s : point de départ équilibré pour une RTX 5080 16 Go.
    # Le batch auto (-1) laisse Ultralytics estimer la mémoire disponible.
    model = YOLO(args.weights)
    model.train(
        data=info["yaml"],
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer=args.optimizer,
        lr0=args.lr,
        patience=args.patience,
        cos_lr=True,
        amp=True,
        cache=False,
        close_mosaic=10,
        seed=args.seed,
        deterministic=True,
        plots=True,
        save=True,
        save_period=10,
        verbose=True,
    )
    print("Entraînement terminé. Consultez les poids et métriques dans le dossier runs.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tuning YOLO pour déchets ou poissons."
    )
    parser.add_argument("--data", required=True, help="Chemin vers le data.yaml YOLO.")
    parser.add_argument("--weights", default="yolo11s.pt",
                        help="Poids préentraînés : yolo11n/s/m.pt.")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=-1,
                        help="-1 = batch auto Ultralytics ; sinon entier positif.")
    parser.add_argument("--device", default="auto", help="auto, 0, 0,1 ou cpu.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--optimizer", default="AdamW",
                        choices=["SGD", "Adam", "AdamW", "auto"])
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="waste_or_fish")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def validate_classification_dataset(root: str | Path) -> dict:
    root = Path(root).resolve()
    split_classes = {}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Split '{split}' absent : {split_dir}. "
                "Le classifieur YOLO exige train/val/test."
            )
        classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        if not classes:
            raise ValueError(f"Aucune classe trouvée dans {split_dir}")
        for class_name in classes:
            count = sum(
                1 for p in (split_dir / class_name).rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if count == 0:
                raise ValueError(f"Classe vide : {split_dir / class_name}")
        split_classes[split] = classes
    if not (split_classes["train"] == split_classes["val"] == split_classes["test"]):
        raise ValueError(f"Les classes diffèrent entre splits : {split_classes}")
    return {"root": str(root), "classes": split_classes["train"]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tuning d'un classifieur YOLO préentraîné."
    )
    parser.add_argument("--data", required=True, help="Racine train/val/test par classe.")
    parser.add_argument("--weights", default="yolo11s-cls.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=-1, help="-1 = batch auto.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", default="runs/classify")
    parser.add_argument("--name", default="fish_yolo11s_cls")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz < 32 or args.batch == 0 or args.batch < -1:
        parser.error("epochs/imgsz doivent être positifs et batch vaut -1 ou un entier positif.")

    info = validate_classification_dataset(args.data)
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("AVERTISSEMENT : CUDA indisponible, l'entraînement sera lent.")
    else:
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} Gio")
    print(f"Classes ({len(info['classes'])}) : {info['classes']}")

    model = YOLO(args.weights)
    model.train(
        data=info["root"],
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=device,
        workers=args.workers,
        pretrained=True,
        optimizer="AdamW",
        lr0=args.lr,
        patience=args.patience,
        cos_lr=True,
        amp=True,
        dropout=0.2,
        cache=False,
        seed=args.seed,
        deterministic=True,
        plots=True,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    best_path = Path(args.project) / args.name / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Checkpoint best.pt introuvable : {best_path}")
    best_model = YOLO(str(best_path))
    metrics = best_model.val(
        data=info["root"],
        split="test",
        imgsz=args.imgsz,
        device=device,
        plots=True,
        project=args.project,
        name=f"{args.name}_test",
        exist_ok=True,
    )
    summary = {
        "weights": str(best_path.resolve()),
        "dataset": info["root"],
        "classes": info["classes"],
        "test_top1": float(metrics.top1),
        "test_top5": float(metrics.top5),
    }
    output_dir = Path(args.project) / f"{args.name}_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

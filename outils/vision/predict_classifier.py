from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import timm
from PIL import Image
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classification d'images avec un checkpoint fine-tuné."
    )
    parser.add_argument("--weights", required=True, help="Checkpoint best.pt.")
    parser.add_argument("--source", required=True, help="Image ou dossier d'images.")
    parser.add_argument("--device", default="auto", help="auto, 0 ou cpu.")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--output", default="runs/classification/predictions.csv")
    args = parser.parse_args()

    checkpoint_path, source = Path(args.weights), Path(args.source)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    if not source.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")
    if args.topk < 1:
        parser.error("--topk doit être >= 1.")

    device_name = "0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device("cuda" if device_name == "0" else device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint["model_name"]
    model = timm.create_model(
        model_name, pretrained=False, num_classes=len(classes)
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    images = (
        [source] if source.is_file()
        else sorted(p for p in source.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    )
    if not images:
        raise ValueError(f"Aucune image reconnue dans : {source}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode(), output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "predicted_class", "confidence", "top_k"])
        for image_path in images:
            try:
                with Image.open(image_path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16,
                    enabled=device.type == "cuda"
                ):
                    probabilities = torch.softmax(model(tensor), dim=1)[0]
                k = min(args.topk, len(classes))
                scores, indices = torch.topk(probabilities, k=k)
                predicted = classes[int(indices[0])]
                confidence = float(scores[0])
                top = "; ".join(
                    f"{classes[int(index)]}:{float(score):.4f}"
                    for score, index in zip(scores, indices)
                )
                writer.writerow([str(image_path), predicted, f"{confidence:.6f}", top])
                rows.append((image_path, predicted, confidence))
                print(f"{image_path.name}: {predicted} ({confidence:.3f})")
            except (OSError, ValueError) as exc:
                print(f"Image ignorée ({image_path}) : {exc}")

    print(f"Résultats CSV : {output_path.resolve()}")
    print(f"Images classifiées : {len(rows)} / {len(images)}")


if __name__ == "__main__":
    main()

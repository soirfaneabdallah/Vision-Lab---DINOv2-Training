from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from tqdm.auto import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(root: Path, image_size: int, batch_size: int, workers: int):
    train_dir, val_dir, test_dir = (root / name for name in ("train", "val", "test"))
    for directory in (train_dir, val_dir, test_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Split absent : {directory}. Préparez les dossiers train/val/test.")
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.70, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError("Les classes et leur ordre doivent être identiques dans train, val et test.")
    pin = torch.cuda.is_available()
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
        train_ds.classes,
    )


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        bar = tqdm(loader, desc="train" if train else "validation", leave=False)
        for images, labels in bar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
            bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / max(count,1):.3f}")
    return total_loss / max(count, 1), correct / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description="Fine-tuning d'un classifieur préentraîné.")
    parser.add_argument("--data", required=True, help="Dossier contenant train/val/test par classe.")
    parser.add_argument("--model", default="convnext_tiny", help="Nom d'un modèle timm préentraîné.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/classification/model")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    else:
        print("CUDA indisponible : entraînement CPU.")
    train_loader, val_loader, test_loader, classes = make_loaders(Path(args.data), args.imgsz, args.batch, args.workers)
    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best_acc, best_path, stale = -1.0, output / "best.pt", 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, scaler, device, False)
        scheduler.step()
        record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc}
        history.append(record)
        print(f"Epoch {epoch:03d}/{args.epochs} | train acc={train_acc:.4f} | val acc={val_acc:.4f} | val loss={val_loss:.4f}")
        if val_acc > best_acc:
            best_acc, stale = val_acc, 0
            torch.save({"model": model.state_dict(), "model_name": args.model, "classes": classes, "image_size": args.imgsz, "best_val_acc": best_acc}, best_path)
        else:
            stale += 1
        if stale >= 10:
            print("Early stopping : aucune amélioration validation depuis 10 époques.")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, scaler, device, False)
    summary = {"model": args.model, "classes": classes, "best_val_acc": best_acc, "test_loss": test_loss, "test_acc": test_acc, "history": history}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"TEST | loss={test_loss:.4f} | accuracy={test_acc:.4f}")
    print(f"Meilleur modèle : {best_path}")


if __name__ == "__main__":
    main()

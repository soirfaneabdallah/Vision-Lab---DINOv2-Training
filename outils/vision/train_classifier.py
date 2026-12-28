from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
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
            raise FileNotFoundError(
                f"Split absent : {directory}. Préparez les dossiers train/val/test."
            )
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.70, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(
            brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03
        ),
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
        raise ValueError(
            "Les classes et leur ordre doivent être identiques dans train, val et test."
        )
    pin = torch.cuda.is_available()
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": pin,
        "persistent_workers": workers > 0,
    }
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
        train_ds.classes,
        train_ds.targets,
    )


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    all_targets, all_predictions = [], []
    num_classes = None
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        bar = tqdm(loader, desc="train" if train else "validation", leave=False)
        for images, labels in bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                num_classes = logits.shape[1]
                loss = criterion(logits, labels)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            predictions = logits.argmax(1)
            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            count += labels.size(0)
            all_targets.extend(labels.detach().cpu().tolist())
            all_predictions.extend(predictions.detach().cpu().tolist())
            bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / max(count, 1):.3f}",
            )
    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=list(range(num_classes or 0)),
        average="macro",
        zero_division=0,
    )
    return total_loss / max(count, 1), correct / max(count, 1), float(macro_f1)


def evaluate_test(model, loader, criterion, device, classes, output: Path):
    model.eval()
    y_true, y_pred = [], []
    total_loss, count = 0.0, 0
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="test", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, labels)
            predictions = logits.argmax(1)
            total_loss += loss.item() * labels.size(0)
            count += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    np.savetxt(output / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    summary = {
        "test_loss": total_loss / max(count, 1),
        "test_accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "test_macro_f1": float(f1_score(
            y_true, y_pred, labels=list(range(len(classes))),
            average="macro", zero_division=0
        )),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning d'un classifieur préentraîné."
    )
    parser.add_argument(
        "--data", required=True,
        help="Dossier contenant train/val/test par classe.",
    )
    parser.add_argument(
        "--model", default="convnext_tiny",
        help="Nom d'un modèle timm préentraîné.",
    )
    parser.add_argument(
        "--weights", default=None,
        help="Checkpoint de classification existant pour poursuivre le fine-tuning.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--freeze-epochs", type=int, default=3, help="Époques initiales avec backbone gelé.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/classification/model")
    args = parser.parse_args()

    if args.batch < 1 or args.epochs < 1 or args.imgsz < 32:
        parser.error("--batch et --epochs doivent être positifs ; --imgsz >= 32.")
    if args.freeze_epochs < 0 or args.freeze_epochs >= args.epochs:
        parser.error("--freeze-epochs doit être compris entre 0 et epochs-1.")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    else:
        print("CUDA indisponible : entraînement CPU.")

    train_loader, val_loader, test_loader, classes, train_targets = make_loaders(
        Path(args.data), args.imgsz, args.batch, args.workers
    )
    if args.weights:
        checkpoint_path = Path(args.weights)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint de départ introuvable : {checkpoint_path}")
        source_checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if source_checkpoint.get("model_name") != args.model:
            raise ValueError(
                f"Le checkpoint utilise {source_checkpoint.get('model_name')}, "
                f"mais --model={args.model}."
            )
        source_classes = source_checkpoint.get("classes")
        if not source_classes:
            raise ValueError("Le checkpoint ne contient pas la liste de classes.")
        model = timm.create_model(
            args.model, pretrained=False, num_classes=len(source_classes)
        )
        model.load_state_dict(source_checkpoint["model"], strict=True)
        if source_classes != classes:
            model.reset_classifier(num_classes=len(classes))
            print(
                "Taxonomie différente : backbone transféré depuis le checkpoint, "
                "nouvelle tête de classification initialisée."
            )
        else:
            print("Taxonomie identique : backbone et tête chargés depuis le checkpoint.")
    else:
        model = timm.create_model(
            args.model, pretrained=True, num_classes=len(classes)
        )
    model = model.to(device)

    # Phase 1 : entraîner uniquement la tête, puis dégeler le backbone.
    # Cette stratégie réduit le risque de détruire les représentations préentraînées
    # lorsque le dataset local (notamment les poissons) est de petite taille.
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier_head = model.get_classifier()
    for parameter in classifier_head.parameters():
        parameter.requires_grad = True

    # Pondération inverse de fréquence pour limiter le biais vers les classes majoritaires.
    counts = np.bincount(train_targets, minlength=len(classes)).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError("Au moins une classe est absente du split train.")
    class_weights = counts.sum() / (len(classes) * counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best_acc, best_f1, best_path, stale = -1.0, -1.0, output / "best.pt", 0
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            for parameter in model.parameters():
                parameter.requires_grad = True
            print("Backbone dégelé : fine-tuning complet activé.")
        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, True
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, False
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train acc={train_acc:.4f} F1={train_f1:.4f} | "
            f"val acc={val_acc:.4f} F1={val_f1:.4f} | val loss={val_loss:.4f}"
        )
        if val_f1 > best_f1:
            best_acc, best_f1, stale = val_acc, val_f1, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": args.model,
                    "classes": classes,
                    "initialized_from": str(args.weights) if args.weights else "timm_pretrained",
                    "image_size": args.imgsz,
                    "best_val_acc": best_acc,
                    "best_val_macro_f1": best_f1,
                },
                best_path,
            )
        else:
            stale += 1
        if stale >= 10:
            print("Early stopping : aucune amélioration validation depuis 10 époques.")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate_test(
        model, test_loader, criterion, device, classes, output
    )
    summary = {
        "model": args.model,
        "classes": classes,
        "initialized_from": str(args.weights) if args.weights else "timm_pretrained",
        "class_weights": class_weights.tolist(),
        "best_val_acc": best_acc,
        "best_val_macro_f1": best_f1,
        "history": history,
        **test_metrics,
    }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"TEST | loss={test_metrics['test_loss']:.4f} | "
        f"accuracy={test_metrics['test_accuracy']:.4f} | "
        f"macro-F1={test_metrics['test_macro_f1']:.4f}"
    )
    print(f"Meilleur modèle : {best_path}")


if __name__ == "__main__":
    main()

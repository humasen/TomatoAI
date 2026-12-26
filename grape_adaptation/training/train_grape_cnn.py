import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "grape_classes.json"


def load_class_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_grape_model(
    num_classes: int,
    pretrained_weights_path: str | None = None,
    freeze_backbone: bool = True,
) -> nn.Module:
   
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if pretrained_weights_path and Path(pretrained_weights_path).exists():
        state_dict = torch.load(pretrained_weights_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Loaded TomatoAI base weights from: {pretrained_weights_path}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )
    return model


def get_dataloaders(data_dir: str, batch_size: int = 32, img_size: int = 224):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected 'train/' and 'val/' folders inside {data_dir}")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader


def train(
    data_dir: str,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    base_weights: str | None = None,
    output_path: str = "grape_cnn.pt",
):
    cfg = load_class_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device} | Total classes: {cfg['total_classes']}")

    model = build_grape_model(
        num_classes=cfg["total_classes"],
        pretrained_weights_path=base_weights,
        freeze_backbone=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = running_loss / max(len(train_loader), 1)
        val_acc = (correct / total) * 100 if total > 0 else 0.0
        print(f"Epoch [{epoch:02d}/{epochs}] - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.2f}%")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output_path)

    print(f"[DONE] Best Val Acc: {best_acc:.2f}% | Saved weights to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/adapt TomatoAI CNN for grape cultivation.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with train/ and val/ subfolders")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-weights", type=str, default=None, help="Optional TomatoAI checkpoint path")
    parser.add_argument("--output", type=str, default="grape_cnn.pt")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_weights=args.base_weights,
        output_path=args.output,
    )

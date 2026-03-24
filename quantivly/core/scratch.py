"""
Simple CNN Training Script for MedMNIST Image Classification
=============================================================
Uses PyTorch and the MedMNIST library to train a CNN classifier.

Usage:
    python train_medmnist.py                          # defaults: PathMNIST, 10 epochs
    python train_medmnist.py --dataset bloodmnist      # pick a different dataset
    python train_medmnist.py --epochs 20 --lr 0.0005   # tweak hyperparameters

Available datasets (28x28 images):
    pathmnist, dermamnist, octmnist, pneumoniamnist, retinamnist,
    breastmnist, bloodmnist, tissuemnist, organamnist, organcmnist, organsmnist
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

import medmnist
from medmnist import INFO

# ──────────────────────────────────────────────
# 1.  CNN Model
# ──────────────────────────────────────────────
class SimpleCNN(nn.Module):
    """A lightweight CNN suitable for 28x28 MedMNIST images."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                        # 28 -> 14

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                        # 14 -> 7

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                # 7 -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ──────────────────────────────────────────────
# 2.  Training & Evaluation helpers
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# ──────────────────────────────────────────────
# 3.  Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train a CNN on MedMNIST")
    parser.add_argument("--dataset", type=str, default="pathmnist",
                        help="MedMNIST dataset name (default: pathmnist)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_path", type=str, default="best_model.pth")
    args = parser.parse_args()

    # --- Dataset info ---
    info = INFO[args.dataset]
    n_channels = info["n_channels"]
    n_classes = len(info["label"])
    DataClass = getattr(medmnist, info["python_class"])

    print(f"Dataset   : {args.dataset}")
    print(f"Channels  : {n_channels}  |  Classes: {n_classes}")
    print(f"Task      : {info['task']}")
    print("-" * 50)

    # --- Transforms ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * n_channels,
                             std=[0.5] * n_channels),
    ])
    # --- Data loaders ---
    train_ds = DataClass(split="train", transform=transform,
                         download=True, root=args.data_dir)
    val_ds   = DataClass(split="val",   transform=transform,
                         download=True, root=args.data_dir)
    test_ds  = DataClass(split="test",  transform=transform,
                         download=True, root=args.data_dir)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, num_workers=2)

    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}  |  Test: {len(test_ds)}")
    print("-" * 50)

    # --- Model, loss, optimizer, scheduler ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device    : {device}\n")

    model = SimpleCNN(n_channels, n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training loop ---
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    # --- Final test evaluation ---
    print("\n" + "=" * 50)
    model.load_state_dict(torch.load(args.save_path, weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy: {test_acc:.4f}  (loss: {test_loss:.4f})")
    print(f"Model saved to: {args.save_path}")


if __name__ == "__main__":
    main()
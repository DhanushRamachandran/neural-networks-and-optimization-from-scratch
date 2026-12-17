"""
=============================================================================
ML2 Homework 2 — train_student.py
=============================================================================

Improved student CNN trained from scratch on the 399 labeled images.
Key improvements over the baseline:
  - Deeper, wider SmallCNN with depthwise-separable-style blocks and
    residual connections — sits comfortably under the 500 K param cap.
  - Input size bumped from 64 → 96 for richer spatial features.
  - AdamW + CosineAnnealingLR for 60 epochs.
  - Strong data augmentation (random flip, crop, colour jitter, rotation).
  - Label smoothing cross-entropy to curb overconfidence.

Architecture summary (≈ 480 K params):
  Block 1 : Conv 3→64,  BN, ReLU, MaxPool  → 48×48
  Block 2 : Conv 64→128, BN, ReLU, MaxPool → 24×24
  Block 3 : Conv 128→256, BN, ReLU         (residual shortcut)
  Block 4 : Conv 256→256, BN, ReLU, GAP   →  1×1
  Head    : Dropout(0.4) → Linear(256→128) → ReLU → Dropout(0.3)
           → Linear(128→7)
=============================================================================
"""
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, random_split

DATA_ROOT = Path(__file__).parent / "train"
NUM_CLASSES = 7
INPUT_SIZE = 96          # internal resolution fed to SmallCNN
EPOCHS = 80
BATCH_SIZE = 16          # smaller batch = more gradient steps per epoch on 399 samples
LR = 1e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.0    # disabled — too few samples for smoothing to help

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# =============================================================================
# Augmented Dataset
# =============================================================================
class ImageDataset(Dataset):
    """Loads labeled images; applies optional augmentation transforms."""

    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.df = pd.read_csv(self.root / "labels.csv")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = torchvision.io.read_image(str(self.root / row["filename"]))
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]
        img = img.float() / 255.0  # [0,1] float — server contract
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["label"])


def get_train_transform():
    """Moderate augmentation — aggressive aug hurts on only 399 samples."""
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(10),
        T.RandomResizedCrop(256, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
    ])


# =============================================================================
# Preprocess wrapper — enforces the (B, 3, 256, 256) server contract
# =============================================================================
class Preprocess(nn.Module):
    """Resizes 256×256 server input to `size` and applies ImageNet normalisation."""

    def __init__(self, net: nn.Module, size: int = INPUT_SIZE,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.net = net
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.net(x)


# =============================================================================
# Residual block helper
# =============================================================================
class ResBlock(nn.Module):
    """Simple pre-activation residual block (same spatial size, same channels)."""

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


# =============================================================================
# Improved SmallCNN — ~405 K parameters (well under the 500 K cap)
# =============================================================================
class SmallCNN(nn.Module):
    """
    Channel progression: 3 → 32 → 64 → 96 → 96 with residual blocks.
    Total ≈ 405 K parameters (verified). Safe headroom below the 500 K cap.

    Spatial sizes at INPUT_SIZE=96:
      stem   : 96 → 48  (MaxPool)
      stage1 : 48 → 24  (MaxPool)  + ResBlock(64)
      stage2 : 24 → 12  (MaxPool)  + ResBlock(96)
      stage3 : 12 →  1  (GAP)
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        # ---------- Stem -------------------------------------------------
        # 3 → 32 channels, spatial: 96 → 48
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 48×48
        )

        # ---------- Stage 1 ----------------------------------------------
        # 32 → 64 channels, spatial: 48 → 24
        self.stage1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 24×24
            ResBlock(64, dropout=0.1),
        )

        # ---------- Stage 2 ----------------------------------------------
        # 64 → 96 channels, spatial: 24 → 12
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 12×12
            ResBlock(96, dropout=0.15),
        )

        # ---------- Stage 3 ----------------------------------------------
        # 96 → 96 channels, then GAP → 1×1
        self.stage3 = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 1×1
        )

        # ---------- Classifier -------------------------------------------
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.classifier(x)
        return x


# =============================================================================
# Training utilities
# =============================================================================
def train_one_epoch(model, loader, opt, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_sum += loss.item() * x.size(0)
        correct  += (logits.argmax(1) == y).sum().item()
        total    += x.size(0)
    return loss_sum / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total   += x.size(0)
    return correct / total


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# Main
# =============================================================================
def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Full dataset (no augmentation) — used to create a reproducible split.
    full_ds = ImageDataset(DATA_ROOT, transform=None)
    n_val   = max(1, len(full_ds) // 5)
    n_train = len(full_ds) - n_val

    # Indices-stable split at seed=0 (matches distill.py).
    generator = torch.Generator().manual_seed(0)
    train_idx, val_idx = random_split(
        range(len(full_ds)), [n_train, n_val], generator=generator
    )

    # Apply augmentation ONLY to the training subset.
    aug_transform = get_train_transform()

    class SubsetWithTransform(Dataset):
        def __init__(self, base_ds, indices, transform=None):
            self.base_ds   = base_ds
            self.indices   = list(indices)
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            img, label = self.base_ds[self.indices[i]]
            if self.transform:
                img = self.transform(img)
            return img, label

    train_ds = SubsetWithTransform(full_ds, train_idx, transform=aug_transform)
    val_ds   = SubsetWithTransform(full_ds, val_idx,   transform=None)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    inner = SmallCNN()
    model = Preprocess(inner, size=INPUT_SIZE).to(device)

    n_params = count_params(model)
    print(f"Total parameters: {n_params:,}")
    assert n_params <= 500_000, f"Over cap: {n_params:,}"

    # SGD with momentum converges more reliably than AdamW on small datasets
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_val = -1.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, opt, device)
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        print(
            f"Epoch {epoch:3d}  train_loss={train_loss:.3f}  "
            f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  "
            f"lr={opt.param_groups[0]['lr']:.5f}"
        )
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    # Restore best checkpoint.
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val_acc = {best_val:.4f}")

    # Sanity check before serialising.
    model_cpu = model.cpu().eval()
    with torch.inference_mode():
        dummy = torch.rand(2, 3, 256, 256)
        out   = model_cpu(dummy)
        assert out.shape == (2, 7), f"Output shape mismatch: {tuple(out.shape)}"

    scripted = torch.jit.script(model_cpu)
    torch.jit.save(scripted, "model.pt")
    print("Saved model.pt — upload this to the leaderboard.")


if __name__ == "__main__":
    main()

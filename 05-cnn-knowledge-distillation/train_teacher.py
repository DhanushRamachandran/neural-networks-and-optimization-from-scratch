"""
=============================================================================
ML2 Homework 2 — train_teacher.py
=============================================================================

Fine-tunes a pretrained EfficientNet-B0 teacher on the 399 labeled images,
then caches soft logits for the 798 unlabeled images.

Improvements over the baseline:
  - Training augmentation: random flip/rotation, colour jitter, random crop.
  - Two-phase LR: lower rate for the backbone, higher for the new head.
  - More fine-tuning epochs (20) — more signal on 399 samples.
  - Cosine LR annealing + weight decay.
  - Saves both teacher weights and soft labels as before.

You can swap the backbone by editing `BACKBONE` and `build_teacher()`.
Cached weights are named after the backbone, so changing it forces a retrain.
=============================================================================
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, random_split

TRAIN_ROOT     = Path(__file__).parent / "train"
UNLABELED_ROOT = Path(__file__).parent / "unlabeled"
BACKBONE       = "efficientnet_b0"
TEACHER_STATE_PATH = Path(__file__).parent / f"teacher_{BACKBONE}.pth"
NUM_CLASSES    = 7
IMAGENET_MEAN  = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD   = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EPOCHS         = 20   # more epochs than the baseline (was 10)
IMG_SIZE       = 224  # EfficientNet native resolution


# =============================================================================
# Augmentation transforms
# =============================================================================
def get_train_aug():
    """Strong augmentation applied inside the dataset __getitem__."""
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.05),
    ])


# =============================================================================
# Datasets
# =============================================================================
class LabeledDataset(Dataset):
    def __init__(self, root: Path, size: int = IMG_SIZE, augment: bool = False):
        self.root    = root
        self.df      = pd.read_csv(root / "labels.csv")
        self.size    = size
        self.augment = get_train_aug() if augment else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = torchvision.io.read_image(str(self.root / row["filename"]))
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]
        img = img.float() / 255.0

        if self.augment is not None:
            img = self.augment(img)

        # Always resize to model input size and normalise.
        img = F.interpolate(img.unsqueeze(0), size=self.size,
                            mode="bilinear", align_corners=False).squeeze(0)
        img = (img - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        return img, int(row["label"])


class UnlabeledDataset(Dataset):
    def __init__(self, root: Path, size: int = IMG_SIZE):
        self.root      = root
        self.filenames = sorted(p.name for p in root.glob("*.jpg"))
        self.size      = size

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, i):
        fn  = self.filenames[i]
        img = torchvision.io.read_image(str(self.root / fn))
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]
        img = img.float() / 255.0
        img = F.interpolate(img.unsqueeze(0), size=self.size,
                            mode="bilinear", align_corners=False).squeeze(0)
        img = (img - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        return img, fn


# =============================================================================
# Model
# =============================================================================
def build_teacher(num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    EfficientNet-B0 with a fresh 7-class head.
    Swap to efficientnet_b3 / resnet50 / convnext_tiny etc. as needed.
    """
    m = torchvision.models.efficientnet_b0(
        weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT
    )
    in_features = m.classifier[1].in_features
    m.classifier[1] = nn.Linear(in_features, num_classes)
    return m


# =============================================================================
# Fine-tuning
# =============================================================================
def fine_tune(model: nn.Module, train_loader, val_loader, epochs: int, device):
    """
    Two-group LR: lower rate for the frozen backbone features, higher for
    the new classification head so the pretrained features don't get destroyed.
    """
    head_params    = list(model.classifier.parameters())
    head_ids       = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 5e-5},
            {"params": head_params,     "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val   = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            n        += x.size(0)
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total   += x.size(0)

        val_acc = correct / total
        print(
            f"Epoch {epoch:2d}  train_loss={loss_sum / n:.3f}  "
            f"val_acc={val_acc:.3f}  "
            f"lr_head={opt.param_groups[1]['lr']:.5f}"
        )

        if val_acc > best_val:
            best_val   = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best teacher val_acc = {best_val:.4f}")


# =============================================================================
# Soft-label generation
# =============================================================================
@torch.inference_mode()
def dump_soft_labels(model, unlabeled_loader, device, out_path: Path, filenames_out: Path):
    model.eval()
    all_logits, all_filenames = [], []
    for x, fns in unlabeled_loader:
        x      = x.to(device)
        logits = model(x).cpu().numpy()
        all_logits.append(logits)
        all_filenames.extend(fns)
    np.save(out_path, np.concatenate(all_logits, axis=0))
    filenames_out.write_text("\n".join(all_filenames) + "\n")
    print(f"Saved {out_path.name}  shape={np.load(out_path).shape}")
    print(f"Saved filename index → {filenames_out.name}")


# =============================================================================
# Main
# =============================================================================
def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 80/20 split (seed=0) — consistent with train_student.py / distill.py.
    # Training split gets augmentation; val split does not.
    train_ds = LabeledDataset(TRAIN_ROOT, augment=True)
    val_ds   = LabeledDataset(TRAIN_ROOT, augment=False)

    full_len = len(train_ds)
    n_val    = max(1, full_len // 5)
    n_train  = full_len - n_val
    generator = torch.Generator().manual_seed(0)
    train_idx, val_idx = random_split(range(full_len), [n_train, n_val], generator=generator)

    from torch.utils.data import Subset
    train_subset = Subset(train_ds, list(train_idx))
    val_subset   = Subset(val_ds,   list(val_idx))

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_subset,   batch_size=16, shuffle=False, num_workers=0)

    teacher = build_teacher().to(device)
    print(f"Teacher parameters: {sum(p.numel() for p in teacher.parameters()):,}")

    if TEACHER_STATE_PATH.exists():
        teacher.load_state_dict(torch.load(TEACHER_STATE_PATH, map_location=device))
        print(f"Loaded teacher weights from {TEACHER_STATE_PATH.name}")
    else:
        fine_tune(teacher, train_loader, val_loader, epochs=EPOCHS, device=device)
        torch.save(teacher.state_dict(), TEACHER_STATE_PATH)
        print(f"Saved teacher weights → {TEACHER_STATE_PATH.name}")

    unlabeled        = UnlabeledDataset(UNLABELED_ROOT)
    unlabeled_loader = DataLoader(unlabeled, batch_size=16, shuffle=False)
    dump_soft_labels(
        teacher, unlabeled_loader, device,
        out_path      = Path(__file__).parent / "teacher_soft_labels.npy",
        filenames_out = Path(__file__).parent / "teacher_filenames.txt",
    )


if __name__ == "__main__":
    main()

"""
=============================================================================
ML2 Homework 2 — distill.py
=============================================================================

Knowledge distillation training. Trains the improved SmallCNN defined in
train_student.py on:
  - Hard cross-entropy loss (with label smoothing) on the labeled split.
  - Temperature-softened KL divergence loss on the unlabeled images, against
    the teacher's pre-softmax logits cached by train_teacher.py.

Combined loss: ALPHA * T² * KL_loss + (1 - ALPHA) * CE_loss

Improvements over the baseline distill.py:
  - Strong data augmentation on the labeled split during distillation.
  - Label smoothing on the CE loss.
  - AdamW + CosineAnnealingLR (warm-restart variant for longer runs).
  - T sweep: run with T in {2, 4, 6, 8} via command-line arg to satisfy
    the assignment's required temperature analysis.
  - Saves best-on-val checkpoint per temperature value so you can compare.

Usage
-----
  python distill.py            # uses default T=4, ALPHA=0.7
  python distill.py --T 2      # temperature sweep
  python distill.py --T 6 --alpha 0.8

Prerequisites
-------------
1. Run train_teacher.py first → teacher_soft_labels.npy + teacher_filenames.txt
2. SmallCNN and Preprocess are imported from train_student.py.

Output: model_T{T}.pt — rename the best one to model.pt before uploading.
=============================================================================
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T_aug
from torch.utils.data import DataLoader, Dataset, Subset, random_split

# Import architecture + helpers from the improved student script.
from train_student import (
    ImageDataset,
    Preprocess,
    SmallCNN,
    count_params,
    get_train_transform,
    INPUT_SIZE,
)

TRAIN_ROOT     = Path(__file__).parent / "train"
UNLABELED_ROOT = Path(__file__).parent / "unlabeled"
SOFT_LABELS    = Path(__file__).parent / "teacher_soft_labels.npy"
FILENAMES      = Path(__file__).parent / "teacher_filenames.txt"
NUM_CLASSES    = 7

# --- Default hyper-parameters (override via CLI) --------------------------
DEFAULT_T     = 4.0    # distillation temperature; sweep {2, 4, 6, 8}
DEFAULT_ALPHA = 0.7    # weight on KD loss; try 0.5–0.9
EPOCHS        = 60
BATCH_LAB     = 32
BATCH_UN      = 64
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
LABEL_SMOOTH  = 0.1


# =============================================================================
# Unlabeled dataset with cached teacher soft logits
# =============================================================================
class UnlabeledWithSoftLabels(Dataset):
    def __init__(self, root: Path, filenames_path: Path, soft_labels_path: Path,
                 transform=None):
        self.root      = root
        self.filenames = filenames_path.read_text().strip().splitlines()
        self.logits    = np.load(soft_labels_path)   # (N, 7)
        self.transform = transform
        assert len(self.filenames) == self.logits.shape[0], (
            "filenames / soft-labels length mismatch — rerun train_teacher.py"
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, i):
        fn  = self.filenames[i]
        img = torchvision.io.read_image(str(self.root / fn))
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]
        img    = img.float() / 255.0                              # (3, 256, 256)
        logits = torch.tensor(self.logits[i], dtype=torch.float32)
        return img, logits


# =============================================================================
# Training helpers
# =============================================================================
class SubsetWithTransform(Dataset):
    """Wraps a Subset and applies an optional transform per sample."""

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


def train_step(student, x_lab, y_lab, x_un, t_logits, opt, T: float, alpha: float):
    student.train()

    # --- CE loss on labeled data ------------------------------------------
    z_lab   = student(x_lab)
    loss_ce = F.cross_entropy(z_lab, y_lab, label_smoothing=LABEL_SMOOTH)

    # --- KD loss on unlabeled data ----------------------------------------
    z_un    = student(x_un)
    loss_kd = F.kl_div(
        F.log_softmax(z_un    / T, dim=1),
        F.softmax(t_logits    / T, dim=1),
        reduction="batchmean",
    ) * (T * T)

    loss = alpha * loss_kd + (1.0 - alpha) * loss_ce
    opt.zero_grad()
    loss.backward()
    # Gradient clipping to stabilise training.
    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=5.0)
    opt.step()
    return loss.item(), loss_ce.item(), loss_kd.item()


@torch.inference_mode()
def evaluate(model, loader, device):
    """Returns (accuracy, mean_cross_entropy)."""
    model.eval()
    correct, total, xent_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits   = model(x)
        correct  += (logits.argmax(1) == y).sum().item()
        xent_sum += F.cross_entropy(logits, y, reduction="sum").item()
        total    += x.size(0)
    return correct / total, xent_sum / total


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Knowledge distillation for ML2-HW2")
    parser.add_argument("--T",     type=float, default=DEFAULT_T,
                        help="Distillation temperature (default 4). Try 2, 4, 6, 8.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Weight on the KD loss (default 0.7).")
    parser.add_argument("--epochs", type=int,  default=EPOCHS)
    args = parser.parse_args()

    T     = args.T
    alpha = args.alpha
    epochs = args.epochs

    print(f"Distillation with T={T}, alpha={alpha}, epochs={epochs}")

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ #
    # Build labeled train / val split — same 80/20 seed=0 as train_baby  #
    # ------------------------------------------------------------------ #
    full_ds   = ImageDataset(TRAIN_ROOT, transform=None)
    full_len  = len(full_ds)
    n_val     = max(1, full_len // 5)
    n_train   = full_len - n_val
    generator = torch.Generator().manual_seed(0)
    train_idx, val_idx = random_split(range(full_len), [n_train, n_val], generator=generator)

    aug       = get_train_transform()
    train_ds  = SubsetWithTransform(full_ds, train_idx, transform=aug)
    val_ds    = SubsetWithTransform(full_ds, val_idx,   transform=None)

    unlabeled = UnlabeledWithSoftLabels(UNLABELED_ROOT, FILENAMES, SOFT_LABELS)

    lab_loader = DataLoader(train_ds, batch_size=BATCH_LAB, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds,   batch_size=BATCH_LAB, shuffle=False, num_workers=0, pin_memory=True)
    un_loader  = DataLoader(unlabeled, batch_size=BATCH_UN,  shuffle=True,  num_workers=0, pin_memory=True)

    # ------------------------------------------------------------------ #
    # Student model                                                        #
    # ------------------------------------------------------------------ #
    student  = Preprocess(SmallCNN(), size=INPUT_SIZE).to(device)
    n_params = count_params(student)
    print(f"Student parameters: {n_params:,}")
    assert n_params <= 500_000, f"Over cap: {n_params:,}"

    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val   = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        un_iter = iter(un_loader)
        total, ce_sum, kd_sum, count = 0.0, 0.0, 0.0, 0

        for x_lab, y_lab in lab_loader:
            try:
                x_un, t_logits = next(un_iter)
            except StopIteration:
                un_iter        = iter(un_loader)
                x_un, t_logits = next(un_iter)

            x_lab    = x_lab.to(device)
            y_lab    = y_lab.to(device)
            x_un     = x_un.to(device)
            t_logits = t_logits.to(device)

            loss, ce, kd = train_step(
                student, x_lab, y_lab, x_un, t_logits, opt, T, alpha
            )
            total  += loss
            ce_sum += ce
            kd_sum += kd
            count  += 1

        scheduler.step()
        val_acc, val_loss = evaluate(student, val_loader, device)
        print(
            f"Epoch {epoch:3d}  loss={total / count:.3f}  "
            f"ce={ce_sum / count:.3f}  kd={kd_sum / count:.3f}  "
            f"lr={opt.param_groups[0]['lr']:.5f}  "
            f"val_acc={val_acc:.4f}  val_loss={val_loss:.4f}"
        )

        if val_acc > best_val:
            best_val   = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in student.state_dict().items()}

    # ------------------------------------------------------------------ #
    # Save best checkpoint                                                 #
    # ------------------------------------------------------------------ #
    if best_state is not None:
        student.load_state_dict(best_state)

    out_name = f"model_T{int(T)}.pt"
    print(f"Best val_acc={best_val:.4f} with T={T} — saving to {out_name}")

    scripted = torch.jit.script(student.cpu().eval())
    torch.jit.save(scripted, out_name)
    print(f"Saved {out_name} — rename to model.pt and upload the best one.")

    # ------------------------------------------------------------------ #
    # T-sweep summary hint (printed at the end for easy copy-paste into   #
    # the report)                                                          #
    # ------------------------------------------------------------------ #
    print(
        f"\n[T-sweep log]  T={T:g}  alpha={alpha:g}  "
        f"epochs={epochs}  best_val_acc={best_val:.4f}"
    )
    print(
        "Re-run with --T 2 / --T 4 / --T 6 / --T 8 to build the full table."
    )

 
if __name__ == "__main__":
    main()

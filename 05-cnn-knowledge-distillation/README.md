# 05 · Lightweight CNN via Transfer Learning and Knowledge Distillation

## Objective
A client is putting a camera on a production line and needs every frame classified into one of **7 classes** in real time. The deployed model must have **fewer than 500,000 parameters**. Only **399 labelled images** are available (57 per class), plus **798 unlabelled images** from the same setting.

## Approach

```mermaid
flowchart LR
    L[399 labelled images] --> T[Teacher: EfficientNet-B0<br/>ImageNet-pretrained, ~5.3M params]
    T -->|soft logits| S[(teacher_soft_labels.npy<br/>798 × 7)]
    U[798 unlabelled images] --> T
    L --> D[Distillation training]
    S --> D
    D --> M[Student SmallCNN<br/>405,031 params, TorchScript]
```

1. **Student from scratch** (`train_student.py`): a `SmallCNN` with residual blocks. A `Preprocess` module resizes 256→96 and applies ImageNet normalisation inside the TorchScript graph, so the exported model needs no external preprocessing.
2. **Teacher fine-tuning** (`train_teacher.py`): EfficientNet-B0 with a new 7-class head and discriminative learning rates (backbone 5e-5, head 3e-4), AdamW, cosine schedule and label smoothing 0.1, trained for 20 epochs. It then writes pre-softmax logits for all unlabelled images.
3. **Knowledge distillation** (`distill.py`):
   `loss = (1 − α)·CE(student, y) + α·T²·KL(softmax(teacher/T) ‖ softmax(student/T))`.
   Labelled and unlabelled loaders run in lockstep. Training uses AdamW with a cosine schedule, gradient clipping and 60 epochs. Temperature is swept over T ∈ {2, 4, 6, 8}.

## Results (from the technical report and training logs)

| Model | Params | Best validation accuracy |
|---|---|---|
| Teacher: EfficientNet-B0 (fine-tuned, 20 epochs) | ~5.3 M | **81.0 %** |
| **Student: SmallCNN distilled, T = 4, α = 0.7** | **405,031** | **56.96 %** |

| Temperature T | 2 | **4** | 6 | 8 |
|---|---|---|---|---|
| Best val acc. (approx.) | ~0.52 | **0.5696** | ~0.54 | ~0.50 |

T = 4 gave the best balance. Softer targets expose similarity between classes, but at T ≥ 6 the distribution becomes so flat that the learning signal weakens. The full analysis is in [`report/technical_report.pdf`](report/technical_report.pdf), and the training logs are in [`figures/`](figures/).

## Repository contents
```
05-cnn-knowledge-distillation/
├── train_student.py         # SmallCNN + Preprocess, training from scratch, TorchScript export
├── train_teacher.py         # EfficientNet-B0 fine-tuning + soft-label dump
├── distill.py               # teacher → student distillation (--T, --alpha, --epochs)
├── teacher_soft_labels.npy  # cached teacher logits (798 × 7)
├── teacher_filenames.txt    # unlabelled filenames, aligned with the logits
├── train/labels.csv         # filename → class label (images not committed)
├── models/student_model_torchscript.pt   # submitted student model (1.7 MB)
├── figures/                 # training-log screenshots
└── report/technical_report.pdf
```

## Data
The images are **not included** (`train/` is 8.4 MB of 399 JPEGs and `unlabeled/` is 17 MB of 798 JPEGs, all 256×256 RGB). They were provided by the course staff. To re-run, place the images in `train/` (alongside `labels.csv`) and `unlabeled/`. The fine-tuned teacher checkpoint (`teacher_efficientnet_b0.pth`, 16 MB) is also excluded; `train_teacher.py` regenerates it.

## How to run
```bash
pip install torch torchvision pandas numpy pillow
python train_student.py          # baseline student → model.pt
python train_teacher.py          # teacher + teacher_soft_labels.npy
python distill.py --T 4          # distilled student → model_T4.pt
```
> Some module docstrings describe earlier iterations of the architecture. The parameter count and results above come from the final report.

# Image Classification System

CNN-based Cats vs Dogs classifier with PyTorch CUDA acceleration and data augmentation.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for architecture search
- Learning rate, batch size, augmentation params
- Early stopping optimization

### Hardware Optimization
- **GPU**: RTX 5090 FE - CNN training with mixed precision (15x speedup)
- **CPU**: Intel Core Ultra 9 285K - Data loading with 8 workers

---

## Project Overview

Build a CNN image classifier from scratch:
- Custom CNN architecture
- Transfer learning with ResNet/EfficientNet
- Data augmentation pipeline
- Mixed precision training

### Dataset
- [Kaggle Cats vs Dogs](https://www.kaggle.com/c/dogs-vs-cats)
- 25,000 images (12,500 per class)

---

## Hardware Optimization

### GPU Optimization (RTX 5090 FE)

```python
import torch
from torch.cuda.amp import autocast, GradScaler

# Optimal batch size for 32GB VRAM
BATCH_SIZE = 128  # Can go up to 256 for smaller models

# Mixed Precision Training (2x speedup!)
scaler = GradScaler()

for images, labels in train_loader:
    images, labels = images.cuda(), labels.cuda()

    optimizer.zero_grad()
    with autocast():  # FP16 forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### CPU Optimization (Ultra 9 285K)

```python
from torch.utils.data import DataLoader

# Optimal DataLoader for Ultra 9 285K
train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=8,          # 8 workers for 24-core CPU
    pin_memory=True,        # Faster GPU transfer
    persistent_workers=True,
    prefetch_factor=2
)

# Parallel data augmentation with albumentations
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.RandomResizedCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])
```

---

## Project Structure

```
|-- .gitignore
|-- LICENSE
|-- README.md
|-- requirements.txt
|-- main.py
|-- compare_models.py
|-- tests/
|   |-- test_data_loading.py
|   |-- test_model_architecture.py
|   |-- test_training.py
|   +-- test_evaluation.py
|-- src/
|   |-- data_loader.py
|   |-- model.py
|   |-- trainer.py
|   +-- evaluation.py
|-- data/                  (gitignored)
|   |-- train/
|   +-- test/
|-- models/                (gitignored)
+-- results/               (gitignored)
```

---

## Getting Started

```bash
# Download data from Kaggle
kaggle competitions download -c dogs-vs-cats

pip install -r requirements.txt

# Run tests first (TDD!)
pytest tests/ -v

# Run training
python main.py --epochs 20 --batch-size 128
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| Accuracy | > 95% |
| Training time | < 30 min |
| Inference | < 10ms/image |
| Test coverage | > 80% |

---

## Skills Demonstrated

- CNN architecture design
- PyTorch with CUDA
- Mixed precision training
- Data augmentation
- Transfer learning
- GPU memory optimization

---

## Overfitting Prevention

### Required Tests
- Train/val accuracy gap < 10%
- Early stopping on validation loss
- Data augmentation effectiveness test
- Dropout impact verification

### Key Checks
```python
# Train/val gap monitoring during training
for epoch in range(epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)

    gap = train_acc - val_acc
    assert gap < 0.10, f"Overfitting at epoch {epoch}: gap={gap:.3f}"

# Early stopping
early_stopping = EarlyStopping(patience=5, min_delta=0.001)
if early_stopping(val_loss):
    print(f"Early stopping at epoch {epoch}")
    break

# Data augmentation reduces overfitting
augmented_acc = train_with_augmentation()
no_aug_acc = train_without_augmentation()
assert augmented_acc >= no_aug_acc - 0.02, "Augmentation should help"
```

### CNN-Specific Overfitting Signs
- Train accuracy >> val accuracy
- Validation loss increasing while train loss decreases
- Model memorizes training images (poor generalization)
- Data augmentation is CRITICAL for CNNs

### Why Data Augmentation Matters
```python
# Without augmentation: 25,000 images
# With augmentation: Virtually infinite variations
transform = A.Compose([
    A.RandomResizedCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.ShiftScaleRotate(p=0.3),
])
```

---

## Author

Logan - AI/ML Engineer

---

## Status: COMPLETE
- 90 tests passing

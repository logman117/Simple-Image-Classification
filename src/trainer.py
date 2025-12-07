"""
Trainer Module for Cats vs Dogs Image Classification
Implements training loop, mixed precision, early stopping, and learning rate scheduling
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Optional, Dict, List, Tuple, Literal
from tqdm import tqdm
import time


class TrainingHistory:
    """Track training history."""

    def __init__(self):
        self.train_loss: List[float] = []
        self.val_loss: List[float] = []
        self.train_acc: List[float] = []
        self.val_acc: List[float] = []
        self.lr: List[float] = []

    def update(
        self,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        lr: Optional[float] = None
    ) -> None:
        """Update history with new epoch results."""
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.train_acc.append(train_acc)
        self.val_acc.append(val_acc)
        if lr is not None:
            self.lr.append(lr)

    def to_dict(self) -> Dict[str, List[float]]:
        """Convert history to dictionary."""
        result = {
            'train_loss': self.train_loss,
            'val_loss': self.val_loss,
            'train_acc': self.train_acc,
            'val_acc': self.val_acc,
        }
        if self.lr:
            result['lr'] = self.lr
        return result

    def get_best_epoch(self, metric: str = 'val_loss') -> int:
        """
        Get best epoch based on metric.

        Args:
            metric: Metric to use ('val_loss', 'val_acc')

        Returns:
            Index of best epoch (0-indexed)
        """
        values = getattr(self, metric)
        if 'loss' in metric:
            return values.index(min(values))
        else:
            return values.index(max(values))


class EarlyStopping:
    """Early stopping callback."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.

        Args:
            val_loss: Current validation loss

        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class Trainer:
    """Trainer class for model training."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        criterion: Optional[nn.Module] = None,
        device: str = 'auto',
        use_amp: bool = False,
        lr: float = 0.001,
        scheduler_type: Optional[Literal['step', 'cosine', 'plateau']] = None,
        epochs: int = 10,
        clip_grad_norm: Optional[float] = None
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train
            optimizer: Optimizer (default: Adam)
            criterion: Loss function (default: CrossEntropyLoss)
            device: Device to train on ('auto', 'cuda', 'cpu')
            use_amp: Whether to use automatic mixed precision
            lr: Learning rate
            scheduler_type: Type of LR scheduler
            epochs: Total epochs (for cosine scheduler)
            clip_grad_norm: Max gradient norm for clipping
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)

        # Optimizer
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Loss function
        if criterion is not None:
            self.criterion = criterion
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Mixed precision
        self.use_amp = use_amp
        self.scaler = GradScaler() if use_amp else None

        # Gradient clipping
        self.clip_grad_norm = clip_grad_norm

        # Learning rate scheduler
        self.scheduler = None
        if scheduler_type == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=7, gamma=0.1
            )
        elif scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs
            )
        elif scheduler_type == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.1, patience=5
            )

    def train_one_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Args:
            train_loader: Training DataLoader

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp and self.device.type == 'cuda':
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)

                self.scaler.scale(loss).backward()

                if self.clip_grad_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    clip_gradients(self.model, self.clip_grad_norm)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()

                if self.clip_grad_norm is not None:
                    clip_gradients(self.model, self.clip_grad_norm)

                self.optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate model.

        Args:
            val_loader: Validation DataLoader

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        early_stopping: Optional[EarlyStopping] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Number of epochs
            early_stopping: Optional early stopping callback
            verbose: Whether to print progress

        Returns:
            Training history dictionary
        """
        history = TrainingHistory()

        for epoch in range(epochs):
            train_loss, train_acc = self.train_one_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            # Get current LR
            current_lr = self.optimizer.param_groups[0]['lr']

            # Update history
            history.update(train_loss, val_loss, train_acc, val_acc, current_lr)

            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Early stopping
            if early_stopping is not None and early_stopping(val_loss):
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                break

        return history.to_dict()


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """
    Clip gradients by global norm.

    Args:
        model: Model with gradients
        max_norm: Maximum gradient norm

    Returns:
        Total gradient norm before clipping
    """
    return nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def detect_overfitting(
    train_acc: float,
    val_acc: float,
    threshold: float = 0.10
) -> Dict[str, bool]:
    """
    Detect overfitting based on train/val accuracy gap.

    Args:
        train_acc: Training accuracy
        val_acc: Validation accuracy
        threshold: Threshold for overfitting detection

    Returns:
        Dictionary with overfitting info
    """
    gap = train_acc - val_acc
    is_overfit = gap > threshold

    return {
        'is_overfit': is_overfit,
        'gap': gap
    }


def check_history_for_overfitting(history: Dict[str, List[float]]) -> Dict[str, bool]:
    """
    Check training history for signs of overfitting.

    Args:
        history: Training history dictionary

    Returns:
        Dictionary with overfitting indicators
    """
    val_loss = history['val_loss']

    # Check if validation loss is increasing in recent epochs
    if len(val_loss) >= 3:
        recent = val_loss[-3:]
        val_loss_increasing = all(recent[i] < recent[i+1] for i in range(len(recent)-1))
    else:
        val_loss_increasing = False

    return {
        'val_loss_increasing': val_loss_increasing
    }

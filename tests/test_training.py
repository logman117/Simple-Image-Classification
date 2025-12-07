"""
TDD Tests for Training - Image Classification
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestTrainer:
    """Tests for the Trainer class."""

    @pytest.fixture
    def sample_model(self):
        """Create a simple model for testing."""
        from model import CatsDogsCNN
        return CatsDogsCNN(num_classes=2)

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data."""
        from data_loader import create_data_loaders

        for i in range(20):
            img = Image.new('RGB', (100, 100))
            label = 'cat' if i < 10 else 'dog'
            img.save(tmp_path / f"{label}.{i}.jpg")

        train_loader, val_loader = create_data_loaders(
            tmp_path, batch_size=4, val_split=0.2, image_size=224
        )
        return train_loader, val_loader

    def test_trainer_creation(self, sample_model):
        """Test trainer can be created."""
        from trainer import Trainer

        trainer = Trainer(sample_model)

        assert trainer is not None
        assert trainer.model is sample_model

    def test_trainer_with_optimizer(self, sample_model):
        """Test trainer with specified optimizer."""
        from trainer import Trainer

        optimizer = torch.optim.Adam(sample_model.parameters(), lr=0.001)
        trainer = Trainer(sample_model, optimizer=optimizer)

        assert trainer.optimizer is optimizer

    def test_trainer_with_criterion(self, sample_model):
        """Test trainer with specified loss criterion."""
        from trainer import Trainer

        criterion = nn.CrossEntropyLoss()
        trainer = Trainer(sample_model, criterion=criterion)

        assert trainer.criterion is criterion


class TestTrainingLoop:
    """Tests for training loop functionality."""

    @pytest.fixture
    def simple_setup(self):
        """Create simple setup for training tests."""
        # Simple linear model
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

        # Simple data
        X = torch.randn(20, 3, 32, 32)
        y = torch.randint(0, 2, (20,))

        dataset = torch.utils.data.TensorDataset(X, y)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=4)
        val_loader = torch.utils.data.DataLoader(dataset, batch_size=4)

        return model, train_loader, val_loader

    def test_train_one_epoch(self, simple_setup):
        """Test single epoch training."""
        from trainer import Trainer

        model, train_loader, val_loader = simple_setup
        trainer = Trainer(model)

        train_loss, train_acc = trainer.train_one_epoch(train_loader)

        assert isinstance(train_loss, float)
        assert isinstance(train_acc, float)
        assert train_loss >= 0
        assert 0 <= train_acc <= 1

    def test_validate(self, simple_setup):
        """Test validation."""
        from trainer import Trainer

        model, train_loader, val_loader = simple_setup
        trainer = Trainer(model)

        val_loss, val_acc = trainer.validate(val_loader)

        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)
        assert val_loss >= 0
        assert 0 <= val_acc <= 1

    def test_train_full(self, simple_setup):
        """Test full training loop."""
        from trainer import Trainer

        model, train_loader, val_loader = simple_setup
        trainer = Trainer(model)

        history = trainer.train(train_loader, val_loader, epochs=2)

        assert 'train_loss' in history
        assert 'val_loss' in history
        assert 'train_acc' in history
        assert 'val_acc' in history
        assert len(history['train_loss']) == 2


class TestMixedPrecisionTraining:
    """Tests for mixed precision (FP16) training."""

    @pytest.fixture
    def simple_setup(self):
        """Create setup for mixed precision tests."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

        X = torch.randn(20, 3, 32, 32)
        y = torch.randint(0, 2, (20,))

        dataset = torch.utils.data.TensorDataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4)

        return model, loader

    def test_trainer_with_mixed_precision(self, simple_setup):
        """Test trainer with mixed precision enabled."""
        from trainer import Trainer

        model, loader = simple_setup
        trainer = Trainer(model, use_amp=True)

        assert trainer.use_amp == True
        assert trainer.scaler is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP")
    def test_train_with_amp(self, simple_setup):
        """Test training with automatic mixed precision."""
        from trainer import Trainer

        model, loader = simple_setup
        model = model.cuda()
        trainer = Trainer(model, use_amp=True, device='cuda')

        # Should train without error
        loss, acc = trainer.train_one_epoch(loader)
        assert loss >= 0


class TestEarlyStopping:
    """Tests for early stopping callback."""

    def test_early_stopping_creation(self):
        """Test early stopping creation."""
        from trainer import EarlyStopping

        early_stop = EarlyStopping(patience=5, min_delta=0.001)

        assert early_stop.patience == 5
        assert early_stop.min_delta == 0.001

    def test_early_stopping_no_stop(self):
        """Test early stopping doesn't trigger on improvement."""
        from trainer import EarlyStopping

        early_stop = EarlyStopping(patience=3)

        # Decreasing loss should not trigger
        assert early_stop(1.0) == False
        assert early_stop(0.9) == False
        assert early_stop(0.8) == False

    def test_early_stopping_triggers(self):
        """Test early stopping triggers after patience."""
        from trainer import EarlyStopping

        early_stop = EarlyStopping(patience=3)

        early_stop(0.5)  # Best so far
        early_stop(0.6)  # Worse - count 1
        early_stop(0.7)  # Worse - count 2
        result = early_stop(0.8)  # Worse - count 3 -> stop

        assert result == True

    def test_early_stopping_reset_on_improvement(self):
        """Test counter resets on improvement."""
        from trainer import EarlyStopping

        early_stop = EarlyStopping(patience=3)

        early_stop(0.5)
        early_stop(0.6)  # Worse
        early_stop(0.4)  # Better - should reset
        result = early_stop(0.5)  # Worse - count 1

        assert result == False


class TestLearningRateScheduler:
    """Tests for learning rate scheduling."""

    def test_step_scheduler(self):
        """Test step learning rate scheduler."""
        from trainer import Trainer

        model = nn.Linear(10, 2)
        trainer = Trainer(model, lr=0.1, scheduler_type='step')

        initial_lr = trainer.optimizer.param_groups[0]['lr']

        # Simulate epochs
        for _ in range(10):
            trainer.scheduler.step()

        final_lr = trainer.optimizer.param_groups[0]['lr']

        assert final_lr <= initial_lr

    def test_cosine_scheduler(self):
        """Test cosine annealing scheduler."""
        from trainer import Trainer

        model = nn.Linear(10, 2)
        trainer = Trainer(model, lr=0.1, scheduler_type='cosine', epochs=10)

        assert trainer.scheduler is not None

    def test_reduce_on_plateau_scheduler(self):
        """Test reduce on plateau scheduler."""
        from trainer import Trainer

        model = nn.Linear(10, 2)
        trainer = Trainer(model, lr=0.1, scheduler_type='plateau')

        # Should reduce LR when loss plateaus
        for _ in range(20):
            trainer.scheduler.step(0.5)  # Constant loss

        final_lr = trainer.optimizer.param_groups[0]['lr']
        assert final_lr < 0.1


class TestOverfittingDetection:
    """Tests for overfitting detection."""

    def test_detect_overfitting(self):
        """Test overfitting detection based on train/val gap."""
        from trainer import detect_overfitting

        train_acc = 0.95
        val_acc = 0.80

        result = detect_overfitting(train_acc, val_acc, threshold=0.10)

        assert result['is_overfit'] == True
        assert abs(result['gap'] - 0.15) < 0.001  # Allow floating point tolerance

    def test_no_overfitting(self):
        """Test no overfitting when gap is small."""
        from trainer import detect_overfitting

        train_acc = 0.90
        val_acc = 0.88

        result = detect_overfitting(train_acc, val_acc, threshold=0.10)

        assert result['is_overfit'] == False

    def test_overfitting_from_history(self):
        """Test overfitting detection from training history."""
        from trainer import check_history_for_overfitting

        history = {
            'train_loss': [1.0, 0.5, 0.2, 0.1],
            'val_loss': [1.0, 0.6, 0.7, 0.8]  # Val loss increasing
        }

        result = check_history_for_overfitting(history)

        assert result['val_loss_increasing'] == True


class TestTrainingHistory:
    """Tests for training history tracking."""

    def test_history_structure(self):
        """Test history has correct structure."""
        from trainer import TrainingHistory

        history = TrainingHistory()
        history.update(train_loss=0.5, val_loss=0.6, train_acc=0.8, val_acc=0.75)

        assert len(history.train_loss) == 1
        assert len(history.val_loss) == 1

    def test_history_to_dict(self):
        """Test converting history to dictionary."""
        from trainer import TrainingHistory

        history = TrainingHistory()
        history.update(train_loss=0.5, val_loss=0.6, train_acc=0.8, val_acc=0.75)

        result = history.to_dict()

        assert 'train_loss' in result
        assert 'val_loss' in result

    def test_history_get_best_epoch(self):
        """Test getting best epoch from history."""
        from trainer import TrainingHistory

        history = TrainingHistory()
        history.update(train_loss=0.5, val_loss=0.6, train_acc=0.8, val_acc=0.75)
        history.update(train_loss=0.3, val_loss=0.4, train_acc=0.9, val_acc=0.85)
        history.update(train_loss=0.2, val_loss=0.5, train_acc=0.95, val_acc=0.80)

        best_epoch = history.get_best_epoch(metric='val_loss')

        assert best_epoch == 1  # 0-indexed, lowest val_loss


class TestGradientClipping:
    """Tests for gradient clipping."""

    def test_gradient_clipping(self):
        """Test gradient clipping is applied."""
        from trainer import Trainer

        model = nn.Linear(10, 2)
        trainer = Trainer(model, clip_grad_norm=1.0)

        assert trainer.clip_grad_norm == 1.0

    def test_gradient_clipping_effect(self):
        """Test gradient clipping limits gradients."""
        from trainer import clip_gradients

        model = nn.Linear(10, 2)

        # Create large gradients
        model.weight.grad = torch.ones_like(model.weight) * 100
        model.bias.grad = torch.ones_like(model.bias) * 100

        max_norm = 1.0
        clip_gradients(model, max_norm)

        # Check gradient norms are clipped
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        assert total_norm <= max_norm + 0.01  # Small tolerance

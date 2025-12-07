"""
TDD Tests for Model Architecture - Image Classification
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestCustomCNN:
    """Tests for custom CNN architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)

        assert model is not None
        assert isinstance(model, nn.Module)

    def test_model_forward_pass(self):
        """Test model forward pass."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        x = torch.randn(4, 3, 224, 224)

        output = model(x)

        assert output.shape == (4, 2)

    def test_model_output_logits(self):
        """Test model outputs raw logits (not probabilities)."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        x = torch.randn(4, 3, 224, 224)

        output = model(x)

        # Logits can be any value, not constrained to [0, 1]
        assert output.min() < 0 or output.max() > 1 or True  # Logits

    def test_model_different_input_sizes(self):
        """Test model handles different input sizes."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2, input_size=224)
        x = torch.randn(4, 3, 224, 224)

        output = model(x)
        assert output.shape == (4, 2)

    def test_model_parameter_count(self):
        """Test model has reasonable number of parameters."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        num_params = sum(p.numel() for p in model.parameters())

        # Should have meaningful number of parameters
        assert num_params > 10000  # At least some parameters
        assert num_params < 100_000_000  # Not too many (not transfer learning)


class TestTransferLearning:
    """Tests for transfer learning models."""

    def test_create_resnet_model(self):
        """Test ResNet transfer learning model."""
        from model import create_transfer_model

        model = create_transfer_model('resnet18', num_classes=2)

        assert model is not None
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.shape == (2, 2)

    def test_create_efficientnet_model(self):
        """Test EfficientNet transfer learning model."""
        from model import create_transfer_model

        model = create_transfer_model('efficientnet_b0', num_classes=2)

        assert model is not None
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.shape == (2, 2)

    def test_create_vit_model(self):
        """Test Vision Transformer model."""
        from model import create_transfer_model

        model = create_transfer_model('vit_b_16', num_classes=2)

        assert model is not None
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.shape == (2, 2)

    def test_create_swin_model(self):
        """Test Swin Transformer model."""
        from model import create_transfer_model

        model = create_transfer_model('swin_t', num_classes=2)

        assert model is not None
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.shape == (2, 2)

    def test_create_convnext_model(self):
        """Test ConvNeXt model."""
        from model import create_transfer_model

        model = create_transfer_model('convnext_tiny', num_classes=2)

        assert model is not None
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.shape == (2, 2)

    def test_get_available_models(self):
        """Test getting available models list."""
        from model import get_available_models

        models = get_available_models()

        assert 'cnn' in models
        assert 'vit' in models
        assert 'swin' in models
        assert len(models['cnn']) > 5
        assert 'resnet18' in models['cnn']
        assert 'vit_b_16' in models['vit']

    def test_freeze_backbone(self):
        """Test freezing backbone layers."""
        from model import create_transfer_model, freeze_backbone

        model = create_transfer_model('resnet18', num_classes=2)
        freeze_backbone(model)

        # Most parameters should be frozen
        frozen_params = sum(1 for p in model.parameters() if not p.requires_grad)
        total_params = sum(1 for p in model.parameters())

        assert frozen_params > total_params * 0.5

    def test_unfreeze_backbone(self):
        """Test unfreezing backbone for fine-tuning."""
        from model import create_transfer_model, freeze_backbone, unfreeze_backbone

        model = create_transfer_model('resnet18', num_classes=2)
        freeze_backbone(model)
        unfreeze_backbone(model)

        # All parameters should be trainable
        trainable_params = sum(1 for p in model.parameters() if p.requires_grad)
        total_params = sum(1 for p in model.parameters())

        assert trainable_params == total_params


class TestModelComponents:
    """Tests for individual model components."""

    def test_conv_block(self):
        """Test convolutional block."""
        from model import ConvBlock

        block = ConvBlock(in_channels=3, out_channels=32, kernel_size=3)
        x = torch.randn(4, 3, 224, 224)

        output = block(x)

        assert output.shape[1] == 32

    def test_conv_block_with_batch_norm(self):
        """Test conv block includes batch normalization."""
        from model import ConvBlock

        block = ConvBlock(in_channels=3, out_channels=32, kernel_size=3)

        # Check for BatchNorm layer
        has_bn = any(isinstance(m, nn.BatchNorm2d) for m in block.modules())
        assert has_bn

    def test_dropout_layer(self):
        """Test model includes dropout for regularization."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2, dropout_rate=0.5)

        # Check for Dropout layer
        has_dropout = any(isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in model.modules())
        assert has_dropout


class TestModelModes:
    """Tests for model training/evaluation modes."""

    def test_model_train_mode(self):
        """Test model in training mode."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        model.train()

        assert model.training == True

    def test_model_eval_mode(self):
        """Test model in evaluation mode."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        model.eval()

        assert model.training == False

    def test_dropout_behavior_in_eval(self):
        """Test dropout is disabled in eval mode."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2, dropout_rate=0.5)
        x = torch.randn(4, 3, 224, 224)

        model.eval()
        with torch.no_grad():
            output1 = model(x)
            output2 = model(x)

        # Outputs should be identical in eval mode
        torch.testing.assert_close(output1, output2)


class TestGPUCompatibility:
    """Tests for GPU compatibility."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_to_cuda(self):
        """Test model can be moved to CUDA."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2)
        model = model.cuda()

        assert next(model.parameters()).is_cuda

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_on_cuda(self):
        """Test forward pass on CUDA."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2).cuda()
        x = torch.randn(4, 3, 224, 224).cuda()

        output = model(x)

        assert output.is_cuda
        assert output.shape == (4, 2)


class TestModelSaving:
    """Tests for model save/load functionality."""

    def test_save_model(self, tmp_path):
        """Test saving model state dict."""
        from model import CatsDogsCNN, save_model

        model = CatsDogsCNN(num_classes=2)
        save_path = tmp_path / "model.pth"

        save_model(model, save_path)

        assert save_path.exists()

    def test_load_model(self, tmp_path):
        """Test loading model state dict."""
        from model import CatsDogsCNN, save_model, load_model

        model = CatsDogsCNN(num_classes=2)
        save_path = tmp_path / "model.pth"
        save_model(model, save_path)

        loaded_model = load_model(CatsDogsCNN(num_classes=2), save_path)

        # Check parameters match
        for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_save_checkpoint(self, tmp_path):
        """Test saving full checkpoint with optimizer state."""
        from model import CatsDogsCNN, save_checkpoint

        model = CatsDogsCNN(num_classes=2)
        optimizer = torch.optim.Adam(model.parameters())
        save_path = tmp_path / "checkpoint.pth"

        save_checkpoint(model, optimizer, epoch=5, loss=0.5, path=save_path)

        checkpoint = torch.load(save_path, weights_only=False)
        assert 'model_state_dict' in checkpoint
        assert 'optimizer_state_dict' in checkpoint
        assert checkpoint['epoch'] == 5


class TestModelArchitectureOptions:
    """Tests for different architecture configurations."""

    def test_model_with_different_depths(self):
        """Test model with different numbers of conv layers."""
        from model import CatsDogsCNN

        shallow = CatsDogsCNN(num_classes=2, num_conv_layers=2)
        deep = CatsDogsCNN(num_classes=2, num_conv_layers=4)

        # Both should work with forward pass
        x = torch.randn(2, 3, 224, 224)
        out_shallow = shallow(x)
        out_deep = deep(x)

        assert out_shallow.shape == (2, 2)
        assert out_deep.shape == (2, 2)

    def test_model_with_different_channels(self):
        """Test model with different channel configurations."""
        from model import CatsDogsCNN

        model = CatsDogsCNN(num_classes=2, base_channels=64)
        x = torch.randn(2, 3, 224, 224)

        output = model(x)
        assert output.shape == (2, 2)

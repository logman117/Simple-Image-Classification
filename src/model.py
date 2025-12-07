"""
Model Architecture Module for Cats vs Dogs Image Classification
Implements custom CNN, transfer learning models, and Vision Transformers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from pathlib import Path
from typing import Optional, Union, Tuple

# Check for timm (for more models)
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class ConvBlock(nn.Module):
    """Convolutional block with Conv2d, BatchNorm, and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class CatsDogsCNN(nn.Module):
    """Custom CNN for Cats vs Dogs classification."""

    def __init__(
        self,
        num_classes: int = 2,
        input_size: int = 224,
        num_conv_layers: int = 4,
        base_channels: int = 32,
        dropout_rate: float = 0.5
    ):
        super().__init__()

        self.num_classes = num_classes
        self.input_size = input_size
        self.dropout_rate = dropout_rate

        # Build convolutional layers
        layers = []
        in_channels = 3

        for i in range(num_conv_layers):
            out_channels = base_channels * (2 ** i)
            layers.append(ConvBlock(in_channels, out_channels))
            layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Calculate feature map size after conv layers
        # Each MaxPool2d halves the spatial dimensions
        feature_size = input_size // (2 ** num_conv_layers)
        self.flat_features = in_channels * feature_size * feature_size

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_transfer_model(
    model_name: str,
    num_classes: int = 2,
    pretrained: bool = True
) -> nn.Module:
    """
    Create a transfer learning model.

    Args:
        model_name: Name of the backbone model. Supports:
            - CNNs: 'resnet18', 'resnet50', 'efficientnet_b0', 'efficientnet_b1',
                    'mobilenet_v3_small', 'mobilenet_v3_large', 'convnext_tiny',
                    'convnext_small', 'densenet121', 'regnet_y_400mf'
            - Vision Transformers: 'vit_b_16', 'vit_b_32', 'vit_l_16', 'swin_t', 'swin_s'
            - timm models (if installed): 'timm_vit_tiny', 'timm_deit_small', etc.
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights

    Returns:
        Transfer learning model
    """
    weights = 'DEFAULT' if pretrained else None

    # ==================== CNN Models ====================
    if model_name == 'resnet18':
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'resnet50':
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'resnet101':
        model = models.resnet101(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'efficientnet_b1':
        model = models.efficientnet_b1(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'efficientnet_b2':
        model = models.efficientnet_b2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'efficientnet_v2_s':
        model = models.efficientnet_v2_s(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif model_name == 'mobilenet_v3_large':
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif model_name == 'convnext_tiny':
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

    elif model_name == 'convnext_small':
        model = models.convnext_small(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

    elif model_name == 'densenet121':
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    elif model_name == 'densenet169':
        model = models.densenet169(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    elif model_name == 'regnet_y_400mf':
        model = models.regnet_y_400mf(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'regnet_y_800mf':
        model = models.regnet_y_800mf(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # ==================== Vision Transformers ====================
    elif model_name == 'vit_b_16':
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    elif model_name == 'vit_b_32':
        model = models.vit_b_32(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    elif model_name == 'vit_l_16':
        model = models.vit_l_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    elif model_name == 'vit_l_32':
        model = models.vit_l_32(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    # ==================== Swin Transformers ====================
    elif model_name == 'swin_t':
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)

    elif model_name == 'swin_s':
        model = models.swin_s(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)

    elif model_name == 'swin_b':
        model = models.swin_b(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)

    elif model_name == 'swin_v2_t':
        model = models.swin_v2_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)

    elif model_name == 'swin_v2_s':
        model = models.swin_v2_s(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)

    # ==================== MaxViT ====================
    elif model_name == 'maxvit_t':
        model = models.maxvit_t(weights=weights)
        model.classifier[5] = nn.Linear(model.classifier[5].in_features, num_classes)

    # ==================== timm models ====================
    elif model_name.startswith('timm_'):
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required for this model. Install with: pip install timm")

        timm_model_name = model_name[5:]  # Remove 'timm_' prefix
        model = timm.create_model(timm_model_name, pretrained=pretrained, num_classes=num_classes)

    else:
        raise ValueError(f"Unknown model: {model_name}. Available models: "
                        "resnet18, resnet50, resnet101, efficientnet_b0/b1/b2, "
                        "efficientnet_v2_s, mobilenet_v3_small/large, convnext_tiny/small, "
                        "densenet121/169, regnet_y_400mf/800mf, vit_b_16/32, vit_l_16/32, "
                        "swin_t/s/b, swin_v2_t/s, maxvit_t, or timm_<model_name>")

    return model


def get_available_models() -> dict:
    """
    Get dictionary of available models with their categories.

    Returns:
        Dictionary with model categories and names
    """
    models_dict = {
        'cnn': [
            'resnet18', 'resnet50', 'resnet101',
            'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_v2_s',
            'mobilenet_v3_small', 'mobilenet_v3_large',
            'convnext_tiny', 'convnext_small',
            'densenet121', 'densenet169',
            'regnet_y_400mf', 'regnet_y_800mf',
        ],
        'vit': [
            'vit_b_16', 'vit_b_32', 'vit_l_16', 'vit_l_32',
        ],
        'swin': [
            'swin_t', 'swin_s', 'swin_b',
            'swin_v2_t', 'swin_v2_s',
        ],
        'hybrid': [
            'maxvit_t',
        ],
        'custom': [
            'custom',  # Our CatsDogsCNN
        ],
    }

    if TIMM_AVAILABLE:
        models_dict['timm'] = [
            'timm_vit_tiny_patch16_224',
            'timm_deit_tiny_patch16_224',
            'timm_deit_small_patch16_224',
            'timm_beit_base_patch16_224',
            'timm_convnext_nano',
            'timm_efficientformer_l1',
        ]

    return models_dict


def freeze_backbone(model: nn.Module) -> None:
    """
    Freeze backbone layers for transfer learning.

    Args:
        model: Model to freeze
    """
    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze classifier/final layer
    if hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True
    elif hasattr(model, 'classifier'):
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_backbone(model: nn.Module) -> None:
    """
    Unfreeze all layers for fine-tuning.

    Args:
        model: Model to unfreeze
    """
    for param in model.parameters():
        param.requires_grad = True


def save_model(model: nn.Module, path: Union[str, Path]) -> None:
    """
    Save model state dict.

    Args:
        model: Model to save
        path: Path to save to
    """
    torch.save(model.state_dict(), path)


def load_model(model: nn.Module, path: Union[str, Path]) -> nn.Module:
    """
    Load model state dict.

    Args:
        model: Model instance to load weights into
        path: Path to load from

    Returns:
        Model with loaded weights
    """
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: Union[str, Path],
    **kwargs
) -> None:
    """
    Save full training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer to save
        epoch: Current epoch
        loss: Current loss
        path: Path to save to
        **kwargs: Additional items to save
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': loss,
        **kwargs
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: Union[str, Path]
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, float]:
    """
    Load full training checkpoint.

    Args:
        model: Model instance to load weights into
        optimizer: Optimizer instance to load state into
        path: Path to load from

    Returns:
        Tuple of (model, optimizer, epoch, loss)
    """
    checkpoint = torch.load(path, weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)

    return model, optimizer, epoch, loss


def get_model_size(model: nn.Module) -> dict:
    """
    Get model size information.

    Args:
        model: Model to analyze

    Returns:
        Dictionary with size information
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate memory in MB
    param_size_mb = total_params * 4 / (1024 * 1024)  # 4 bytes per float32

    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'param_size_mb': param_size_mb
    }

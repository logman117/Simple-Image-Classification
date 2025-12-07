"""
Data Loading Module for Cats vs Dogs Image Classification
Implements dataset loading, augmentation, and DataLoader creation
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
import numpy as np
from typing import Tuple, Optional, List, Dict, Union
from collections import Counter


class CatsDogsDataset(Dataset):
    """Custom dataset for Cats vs Dogs classification."""

    def __init__(self, root_dir: Union[str, Path], transform=None):
        """
        Initialize the dataset.

        Args:
            root_dir: Directory containing cat.X.jpg and dog.X.jpg images
            transform: Optional transforms to apply to images
        """
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Find all image files
        self.image_paths = []
        self.labels = []

        # Support multiple image formats
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']

        for ext in extensions:
            for img_path in self.root_dir.glob(ext):
                filename = img_path.name.lower()
                if filename.startswith('cat'):
                    self.image_paths.append(img_path)
                    self.labels.append(0)  # Cat = 0
                elif filename.startswith('dog'):
                    self.image_paths.append(img_path)
                    self.labels.append(1)  # Dog = 1

        # Sort for reproducibility
        combined = list(zip(self.image_paths, self.labels))
        combined.sort(key=lambda x: x[0].name)
        if combined:
            self.image_paths, self.labels = zip(*combined)
            self.image_paths = list(self.image_paths)
            self.labels = list(self.labels)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label


def get_train_transforms(image_size: int = 224) -> T.Compose:
    """
    Get training transforms with data augmentation.

    Args:
        image_size: Target image size

    Returns:
        Composed transforms for training
    """
    # ImageNet normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    return T.Compose([
        T.Resize((image_size + 32, image_size + 32)),  # Resize a bit larger
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])


def get_val_transforms(image_size: int = 224) -> T.Compose:
    """
    Get validation/test transforms (no augmentation).

    Args:
        image_size: Target image size

    Returns:
        Composed transforms for validation
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])


def create_data_loaders(
    data_dir: Union[str, Path],
    batch_size: int = 32,
    val_split: float = 0.2,
    image_size: int = 224,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation DataLoaders.

    Args:
        data_dir: Directory containing images
        batch_size: Batch size for DataLoaders
        val_split: Fraction of data to use for validation
        image_size: Target image size
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory for faster GPU transfer
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets with different transforms
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    # Create full dataset first to split
    full_dataset = CatsDogsDataset(data_dir, transform=None)

    # Split indices
    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    # Use generator for reproducibility
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(total_size),
        [train_size, val_size],
        generator=generator
    )

    # Create subset datasets with appropriate transforms
    train_dataset = SubsetWithTransform(full_dataset, list(train_indices), train_transform)
    val_dataset = SubsetWithTransform(full_dataset, list(val_indices), val_transform)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader


class SubsetWithTransform(Dataset):
    """Subset of a dataset with separate transform."""

    def __init__(self, dataset: CatsDogsDataset, indices: List[int], transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        img_path = self.dataset.image_paths[real_idx]
        label = self.dataset.labels[real_idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transform
        if self.transform:
            image = self.transform(image)

        return image, label


def get_class_distribution(data_dir: Union[str, Path]) -> Dict[str, int]:
    """
    Get class distribution from data directory.

    Args:
        data_dir: Directory containing images

    Returns:
        Dictionary with class counts
    """
    data_dir = Path(data_dir)
    cat_count = 0
    dog_count = 0

    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        for img_path in data_dir.glob(ext):
            filename = img_path.name.lower()
            if filename.startswith('cat'):
                cat_count += 1
            elif filename.startswith('dog'):
                dog_count += 1

    return {'cat': cat_count, 'dog': dog_count, 0: cat_count, 1: dog_count}


def get_class_weights(data_dir: Union[str, Path]) -> torch.Tensor:
    """
    Calculate class weights for imbalanced data.

    Args:
        data_dir: Directory containing images

    Returns:
        Tensor with class weights
    """
    distribution = get_class_distribution(data_dir)

    cat_count = distribution['cat']
    dog_count = distribution['dog']
    total = cat_count + dog_count

    if total == 0:
        return torch.tensor([1.0, 1.0])

    # Inverse frequency weighting
    weights = torch.tensor([
        total / (2 * cat_count) if cat_count > 0 else 1.0,
        total / (2 * dog_count) if dog_count > 0 else 1.0
    ])

    return weights


def validate_image(image_path: Union[str, Path]) -> bool:
    """
    Validate that an image file can be opened and is valid.

    Args:
        image_path: Path to image file

    Returns:
        True if valid, False otherwise
    """
    try:
        with Image.open(image_path) as img:
            img.verify()
        # Re-open to check if it can be loaded
        with Image.open(image_path) as img:
            img.load()
        return True
    except Exception:
        return False


def filter_valid_images(data_dir: Union[str, Path]) -> List[Path]:
    """
    Filter and return only valid images from directory.

    Args:
        data_dir: Directory containing images

    Returns:
        List of valid image paths
    """
    data_dir = Path(data_dir)
    valid_paths = []

    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        for img_path in data_dir.glob(ext):
            if validate_image(img_path):
                valid_paths.append(img_path)

    return valid_paths

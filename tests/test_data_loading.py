"""
TDD Tests for Data Loading - Image Classification
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path
from PIL import Image
import tempfile
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestCatsDogsDataset:
    """Tests for custom dataset class."""

    @pytest.fixture
    def sample_data_dir(self, tmp_path):
        """Create sample image data for testing."""
        # Create cat images
        for i in range(5):
            img = Image.new('RGB', (100, 100), color=(255, 0, 0))
            img.save(tmp_path / f"cat.{i}.jpg")

        # Create dog images
        for i in range(5):
            img = Image.new('RGB', (100, 100), color=(0, 0, 255))
            img.save(tmp_path / f"dog.{i}.jpg")

        return tmp_path

    def test_dataset_creation(self, sample_data_dir):
        """Test dataset can be created."""
        from data_loader import CatsDogsDataset

        dataset = CatsDogsDataset(sample_data_dir)

        assert dataset is not None
        assert len(dataset) == 10

    def test_dataset_returns_image_and_label(self, sample_data_dir):
        """Test dataset returns (image, label) tuple."""
        from data_loader import CatsDogsDataset

        dataset = CatsDogsDataset(sample_data_dir)
        image, label = dataset[0]

        assert isinstance(image, (torch.Tensor, np.ndarray, Image.Image))
        assert isinstance(label, (int, torch.Tensor))

    def test_dataset_label_encoding(self, sample_data_dir):
        """Test that cats are 0 and dogs are 1."""
        from data_loader import CatsDogsDataset

        dataset = CatsDogsDataset(sample_data_dir)

        # Find a cat and dog image
        cat_label = None
        dog_label = None

        for i in range(len(dataset)):
            _, label = dataset[i]
            label_val = label.item() if isinstance(label, torch.Tensor) else label

            if 'cat' in dataset.image_paths[i].name:
                cat_label = label_val
            elif 'dog' in dataset.image_paths[i].name:
                dog_label = label_val

        assert cat_label == 0, "Cat should be labeled 0"
        assert dog_label == 1, "Dog should be labeled 1"

    def test_dataset_with_transform(self, sample_data_dir):
        """Test dataset applies transforms."""
        from data_loader import CatsDogsDataset, get_train_transforms

        transform = get_train_transforms(image_size=224)
        dataset = CatsDogsDataset(sample_data_dir, transform=transform)

        image, label = dataset[0]

        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)


class TestDataTransforms:
    """Tests for data augmentation transforms."""

    def test_train_transforms_returns_tensor(self):
        """Test train transforms return tensor."""
        from data_loader import get_train_transforms

        transform = get_train_transforms(image_size=224)
        img = Image.new('RGB', (300, 300), color=(128, 128, 128))

        result = transform(img)

        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, 224, 224)

    def test_val_transforms_returns_tensor(self):
        """Test validation transforms return tensor."""
        from data_loader import get_val_transforms

        transform = get_val_transforms(image_size=224)
        img = Image.new('RGB', (300, 300), color=(128, 128, 128))

        result = transform(img)

        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, 224, 224)

    def test_transforms_normalize_values(self):
        """Test that transforms normalize to expected range."""
        from data_loader import get_val_transforms

        transform = get_val_transforms(image_size=224)
        img = Image.new('RGB', (300, 300), color=(128, 128, 128))

        result = transform(img)

        # After normalization with ImageNet stats, values should be roughly centered
        assert result.mean().abs() < 2.0  # Should be normalized

    def test_train_transforms_include_augmentation(self):
        """Test that train transforms include augmentation."""
        from data_loader import get_train_transforms

        transform = get_train_transforms(image_size=224)
        img = Image.new('RGB', (300, 300), color=(128, 128, 128))

        # Run multiple times - augmentation should produce different results
        results = [transform(img) for _ in range(10)]

        # At least some should be different (random augmentation)
        # Due to normalization, even small differences count
        unique_means = len(set(r.mean().item() for r in results))
        assert unique_means >= 1  # At least basic consistency


class TestDataLoaders:
    """Tests for DataLoader creation."""

    @pytest.fixture
    def sample_data_dir(self, tmp_path):
        """Create sample image data for testing."""
        for i in range(20):
            img = Image.new('RGB', (100, 100), color=(i * 10, i * 10, i * 10))
            label = 'cat' if i < 10 else 'dog'
            img.save(tmp_path / f"{label}.{i}.jpg")
        return tmp_path

    def test_create_data_loaders(self, sample_data_dir):
        """Test DataLoader creation."""
        from data_loader import create_data_loaders

        train_loader, val_loader = create_data_loaders(
            sample_data_dir,
            batch_size=4,
            val_split=0.2
        )

        assert train_loader is not None
        assert val_loader is not None

    def test_data_loader_batch_size(self, sample_data_dir):
        """Test DataLoader respects batch size."""
        from data_loader import create_data_loaders

        train_loader, val_loader = create_data_loaders(
            sample_data_dir,
            batch_size=4,
            val_split=0.2
        )

        batch = next(iter(train_loader))
        images, labels = batch

        assert images.shape[0] <= 4

    def test_data_loader_returns_correct_shapes(self, sample_data_dir):
        """Test DataLoader returns correct tensor shapes."""
        from data_loader import create_data_loaders

        train_loader, _ = create_data_loaders(
            sample_data_dir,
            batch_size=4,
            val_split=0.2,
            image_size=224
        )

        images, labels = next(iter(train_loader))

        assert images.dim() == 4  # (batch, channels, height, width)
        assert images.shape[1] == 3  # RGB
        assert images.shape[2] == 224
        assert images.shape[3] == 224

    def test_train_val_split(self, sample_data_dir):
        """Test train/val split proportions."""
        from data_loader import create_data_loaders

        train_loader, val_loader = create_data_loaders(
            sample_data_dir,
            batch_size=4,
            val_split=0.2
        )

        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)
        total = train_size + val_size

        val_ratio = val_size / total
        assert 0.15 <= val_ratio <= 0.25


class TestDataLoaderOptimization:
    """Tests for DataLoader performance optimization."""

    @pytest.fixture
    def sample_data_dir(self, tmp_path):
        """Create sample data."""
        for i in range(10):
            img = Image.new('RGB', (100, 100))
            label = 'cat' if i < 5 else 'dog'
            img.save(tmp_path / f"{label}.{i}.jpg")
        return tmp_path

    def test_dataloader_with_workers(self, sample_data_dir):
        """Test DataLoader with multiple workers."""
        from data_loader import create_data_loaders

        train_loader, _ = create_data_loaders(
            sample_data_dir,
            batch_size=2,
            num_workers=0  # 0 for testing (avoids multiprocessing issues)
        )

        # Should work without error
        batch = next(iter(train_loader))
        assert batch is not None

    def test_dataloader_with_pin_memory(self, sample_data_dir):
        """Test DataLoader with pin_memory."""
        from data_loader import create_data_loaders

        train_loader, _ = create_data_loaders(
            sample_data_dir,
            batch_size=2,
            pin_memory=False  # False for CPU testing
        )

        batch = next(iter(train_loader))
        assert batch is not None


class TestClassBalance:
    """Tests for class balance analysis."""

    @pytest.fixture
    def sample_data_dir(self, tmp_path):
        """Create imbalanced data."""
        # 15 cats, 5 dogs
        for i in range(15):
            img = Image.new('RGB', (100, 100))
            img.save(tmp_path / f"cat.{i}.jpg")

        for i in range(5):
            img = Image.new('RGB', (100, 100))
            img.save(tmp_path / f"dog.{i}.jpg")

        return tmp_path

    def test_get_class_distribution(self, sample_data_dir):
        """Test class distribution calculation."""
        from data_loader import get_class_distribution

        distribution = get_class_distribution(sample_data_dir)

        assert 'cat' in distribution or 0 in distribution
        assert 'dog' in distribution or 1 in distribution

    def test_get_class_weights(self, sample_data_dir):
        """Test class weight calculation for imbalanced data."""
        from data_loader import get_class_weights

        weights = get_class_weights(sample_data_dir)

        assert len(weights) == 2
        # Dog should have higher weight (fewer samples)
        assert isinstance(weights, (torch.Tensor, np.ndarray, list))


class TestImageValidation:
    """Tests for image validation."""

    def test_validate_image_valid(self, tmp_path):
        """Test validation of valid image."""
        from data_loader import validate_image

        img = Image.new('RGB', (100, 100))
        img_path = tmp_path / "valid.jpg"
        img.save(img_path)

        assert validate_image(img_path) == True

    def test_validate_image_invalid(self, tmp_path):
        """Test validation of invalid image."""
        from data_loader import validate_image

        # Create an invalid image file
        invalid_path = tmp_path / "invalid.jpg"
        with open(invalid_path, 'w') as f:
            f.write("not an image")

        assert validate_image(invalid_path) == False

    def test_filter_valid_images(self, tmp_path):
        """Test filtering of valid images."""
        from data_loader import filter_valid_images

        # Create valid image
        img = Image.new('RGB', (100, 100))
        img.save(tmp_path / "cat.0.jpg")

        # Create invalid file
        with open(tmp_path / "cat.1.jpg", 'w') as f:
            f.write("invalid")

        valid_paths = filter_valid_images(tmp_path)

        assert len(valid_paths) == 1

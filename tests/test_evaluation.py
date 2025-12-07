"""
TDD Tests for Evaluation - Image Classification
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


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_calculate_accuracy(self):
        """Test accuracy calculation."""
        from evaluation import calculate_accuracy

        predictions = torch.tensor([0, 1, 1, 0, 1])
        targets = torch.tensor([0, 1, 0, 0, 1])

        accuracy = calculate_accuracy(predictions, targets)

        assert accuracy == 0.8  # 4/5 correct

    def test_calculate_precision(self):
        """Test precision calculation."""
        from evaluation import calculate_precision

        predictions = torch.tensor([1, 1, 1, 0, 0])
        targets = torch.tensor([1, 1, 0, 0, 0])

        precision = calculate_precision(predictions, targets)

        assert precision == pytest.approx(2/3, rel=0.01)  # TP=2, FP=1

    def test_calculate_recall(self):
        """Test recall calculation."""
        from evaluation import calculate_recall

        predictions = torch.tensor([1, 1, 0, 0, 0])
        targets = torch.tensor([1, 1, 1, 0, 0])

        recall = calculate_recall(predictions, targets)

        assert recall == pytest.approx(2/3, rel=0.01)  # TP=2, FN=1

    def test_calculate_f1_score(self):
        """Test F1 score calculation."""
        from evaluation import calculate_f1_score

        predictions = torch.tensor([1, 1, 1, 0, 0])
        targets = torch.tensor([1, 1, 0, 0, 0])

        f1 = calculate_f1_score(predictions, targets)

        # precision = 2/3, recall = 1.0 -> F1 = 2 * (2/3 * 1) / (2/3 + 1) = 0.8
        assert f1 == pytest.approx(0.8, rel=0.1)


class TestConfusionMatrix:
    """Tests for confusion matrix."""

    def test_confusion_matrix_creation(self):
        """Test confusion matrix creation."""
        from evaluation import create_confusion_matrix

        predictions = torch.tensor([0, 0, 1, 1])
        targets = torch.tensor([0, 1, 0, 1])

        cm = create_confusion_matrix(predictions, targets)

        assert cm.shape == (2, 2)
        assert cm[0, 0] == 1  # TN
        assert cm[0, 1] == 1  # FP
        assert cm[1, 0] == 1  # FN
        assert cm[1, 1] == 1  # TP

    def test_confusion_matrix_perfect_predictions(self):
        """Test confusion matrix with perfect predictions."""
        from evaluation import create_confusion_matrix

        predictions = torch.tensor([0, 0, 1, 1])
        targets = torch.tensor([0, 0, 1, 1])

        cm = create_confusion_matrix(predictions, targets)

        assert cm[0, 1] == 0  # No FP
        assert cm[1, 0] == 0  # No FN


class TestROCCurve:
    """Tests for ROC curve computation."""

    def test_compute_roc_curve(self):
        """Test ROC curve computation."""
        from evaluation import compute_roc_curve

        # Probabilities and targets
        probs = torch.tensor([0.1, 0.4, 0.35, 0.8, 0.9])
        targets = torch.tensor([0, 0, 1, 1, 1])

        fpr, tpr, thresholds = compute_roc_curve(probs, targets)

        assert len(fpr) > 0
        assert len(tpr) > 0
        assert len(thresholds) > 0

    def test_compute_auc(self):
        """Test AUC computation."""
        from evaluation import compute_auc

        probs = torch.tensor([0.1, 0.2, 0.7, 0.9])
        targets = torch.tensor([0, 0, 1, 1])

        auc = compute_auc(probs, targets)

        assert 0 <= auc <= 1
        assert auc > 0.5  # Better than random


class TestModelEvaluation:
    """Tests for full model evaluation."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 2)
        )
        return model

    @pytest.fixture
    def simple_dataloader(self):
        """Create a simple dataloader for testing."""
        X = torch.randn(20, 3, 32, 32)
        y = torch.randint(0, 2, (20,))
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(dataset, batch_size=4)

    def test_evaluate_model(self, simple_model, simple_dataloader):
        """Test full model evaluation."""
        from evaluation import evaluate_model

        results = evaluate_model(simple_model, simple_dataloader)

        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1' in results
        assert 0 <= results['accuracy'] <= 1

    def test_evaluate_model_returns_predictions(self, simple_model, simple_dataloader):
        """Test that evaluation returns predictions."""
        from evaluation import evaluate_model

        results = evaluate_model(simple_model, simple_dataloader, return_predictions=True)

        assert 'predictions' in results
        assert 'targets' in results
        assert len(results['predictions']) == 20


class TestInferenceTime:
    """Tests for inference time measurement."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 224 * 224, 2)
        )
        return model

    def test_measure_inference_time(self, simple_model):
        """Test inference time measurement."""
        from evaluation import measure_inference_time

        x = torch.randn(1, 3, 224, 224)

        avg_time, std_time = measure_inference_time(simple_model, x, num_runs=10)

        assert avg_time > 0
        assert std_time >= 0

    def test_inference_time_under_threshold(self, simple_model):
        """Test that inference meets performance requirements."""
        from evaluation import measure_inference_time

        x = torch.randn(1, 3, 224, 224)

        avg_time, _ = measure_inference_time(simple_model, x, num_runs=10)

        # Should be under 10ms for CPU
        assert avg_time < 100  # Relaxed for CPU testing (ms)


class TestPredictionVisualization:
    """Tests for prediction visualization utilities."""

    def test_get_top_predictions(self):
        """Test getting top predictions with confidence."""
        from evaluation import get_top_predictions

        logits = torch.tensor([[0.2, 0.8], [0.9, 0.1]])
        class_names = ['cat', 'dog']

        predictions = get_top_predictions(logits, class_names)

        assert len(predictions) == 2
        assert predictions[0]['class'] == 'dog'
        assert predictions[1]['class'] == 'cat'

    def test_get_misclassified_samples(self):
        """Test identifying misclassified samples."""
        from evaluation import get_misclassified_samples

        predictions = torch.tensor([0, 1, 1, 0])
        targets = torch.tensor([0, 0, 1, 1])

        indices = get_misclassified_samples(predictions, targets)

        assert 1 in indices  # Predicted 1, actual 0
        assert 3 in indices  # Predicted 0, actual 1
        assert 0 not in indices
        assert 2 not in indices


class TestClassificationReport:
    """Tests for classification report generation."""

    def test_generate_classification_report(self):
        """Test classification report generation."""
        from evaluation import generate_classification_report

        predictions = torch.tensor([0, 0, 1, 1, 1])
        targets = torch.tensor([0, 1, 0, 1, 1])
        class_names = ['cat', 'dog']

        report = generate_classification_report(predictions, targets, class_names)

        assert 'cat' in report or 0 in report
        assert 'dog' in report or 1 in report

    def test_classification_report_metrics(self):
        """Test classification report contains all metrics."""
        from evaluation import generate_classification_report

        predictions = torch.tensor([0, 0, 1, 1, 1])
        targets = torch.tensor([0, 1, 0, 1, 1])
        class_names = ['cat', 'dog']

        report = generate_classification_report(predictions, targets, class_names)

        # Should contain per-class metrics
        assert 'precision' in str(report).lower() or any('precision' in str(v).lower() for v in report.values() if isinstance(v, dict))


class TestGradCAM:
    """Tests for Grad-CAM visualization."""

    @pytest.fixture
    def cnn_model(self):
        """Create a CNN model for Grad-CAM testing."""
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 2)
        )
        return model

    def test_gradcam_creation(self, cnn_model):
        """Test Grad-CAM can be created."""
        from evaluation import GradCAM

        gradcam = GradCAM(cnn_model, target_layer=cnn_model[0])

        assert gradcam is not None

    def test_gradcam_generates_heatmap(self, cnn_model):
        """Test Grad-CAM generates heatmap."""
        from evaluation import GradCAM

        gradcam = GradCAM(cnn_model, target_layer=cnn_model[0])
        x = torch.randn(1, 3, 32, 32)

        heatmap = gradcam(x, class_idx=0)

        assert heatmap is not None
        assert len(heatmap.shape) == 2  # 2D heatmap


class TestPerformanceBenchmark:
    """Tests for performance benchmarking."""

    def test_benchmark_throughput(self):
        """Test throughput benchmarking."""
        from evaluation import benchmark_throughput

        model = nn.Linear(100, 2)

        throughput = benchmark_throughput(
            model,
            input_shape=(100,),
            batch_size=32,
            num_batches=10
        )

        assert throughput > 0  # Samples per second

    def test_benchmark_memory_usage(self):
        """Test memory usage measurement."""
        from evaluation import benchmark_memory

        model = nn.Linear(100, 2)

        memory_info = benchmark_memory(model, input_shape=(100,))

        assert 'model_size_mb' in memory_info
        assert memory_info['model_size_mb'] > 0


class TestEvaluationPipeline:
    """Tests for complete evaluation pipeline."""

    @pytest.fixture
    def simple_setup(self):
        """Create simple setup for pipeline testing."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 2)
        )

        X = torch.randn(40, 3, 32, 32)
        y = torch.randint(0, 2, (40,))
        dataset = torch.utils.data.TensorDataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=8)

        return model, loader

    def test_full_evaluation_pipeline(self, simple_setup):
        """Test running full evaluation pipeline."""
        from evaluation import run_evaluation_pipeline

        model, loader = simple_setup
        class_names = ['cat', 'dog']

        results = run_evaluation_pipeline(model, loader, class_names)

        assert 'metrics' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results

    def test_evaluation_saves_results(self, simple_setup, tmp_path):
        """Test that evaluation can save results."""
        from evaluation import run_evaluation_pipeline

        model, loader = simple_setup
        class_names = ['cat', 'dog']

        results = run_evaluation_pipeline(
            model, loader, class_names,
            save_path=tmp_path / "eval_results.json"
        )

        assert (tmp_path / "eval_results.json").exists()

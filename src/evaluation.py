"""
Evaluation Module for Cats vs Dogs Image Classification
Implements metrics, visualization, and performance benchmarking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json
import time


def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate accuracy.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels

    Returns:
        Accuracy as float
    """
    correct = (predictions == targets).sum().item()
    total = len(targets)
    return correct / total if total > 0 else 0.0


def calculate_precision(predictions: torch.Tensor, targets: torch.Tensor, pos_label: int = 1) -> float:
    """
    Calculate precision for binary classification.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        pos_label: Positive class label

    Returns:
        Precision as float
    """
    true_positives = ((predictions == pos_label) & (targets == pos_label)).sum().item()
    predicted_positives = (predictions == pos_label).sum().item()

    return true_positives / predicted_positives if predicted_positives > 0 else 0.0


def calculate_recall(predictions: torch.Tensor, targets: torch.Tensor, pos_label: int = 1) -> float:
    """
    Calculate recall for binary classification.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        pos_label: Positive class label

    Returns:
        Recall as float
    """
    true_positives = ((predictions == pos_label) & (targets == pos_label)).sum().item()
    actual_positives = (targets == pos_label).sum().item()

    return true_positives / actual_positives if actual_positives > 0 else 0.0


def calculate_f1_score(predictions: torch.Tensor, targets: torch.Tensor, pos_label: int = 1) -> float:
    """
    Calculate F1 score for binary classification.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        pos_label: Positive class label

    Returns:
        F1 score as float
    """
    precision = calculate_precision(predictions, targets, pos_label)
    recall = calculate_recall(predictions, targets, pos_label)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def create_confusion_matrix(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """
    Create confusion matrix.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        num_classes: Number of classes

    Returns:
        Confusion matrix tensor
    """
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for pred, target in zip(predictions, targets):
        cm[target.item(), pred.item()] += 1

    return cm


def compute_roc_curve(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    num_thresholds: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC curve.

    Args:
        probabilities: Predicted probabilities for positive class
        targets: Ground truth labels
        num_thresholds: Number of thresholds to compute

    Returns:
        Tuple of (fpr, tpr, thresholds)
    """
    probs = probabilities.cpu().numpy()
    targets_np = targets.cpu().numpy()

    thresholds = np.linspace(0, 1, num_thresholds)
    tpr_list = []
    fpr_list = []

    for thresh in thresholds:
        predictions = (probs >= thresh).astype(int)

        tp = ((predictions == 1) & (targets_np == 1)).sum()
        tn = ((predictions == 0) & (targets_np == 0)).sum()
        fp = ((predictions == 1) & (targets_np == 0)).sum()
        fn = ((predictions == 0) & (targets_np == 1)).sum()

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        tpr_list.append(tpr)
        fpr_list.append(fpr)

    return np.array(fpr_list), np.array(tpr_list), thresholds


def compute_auc(probabilities: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute AUC (Area Under ROC Curve).

    Args:
        probabilities: Predicted probabilities for positive class
        targets: Ground truth labels

    Returns:
        AUC score
    """
    fpr, tpr, _ = compute_roc_curve(probabilities, targets)

    # Trapezoidal integration
    auc = np.trapz(tpr, fpr)

    # Ensure AUC is positive (might be negative due to ordering)
    return abs(auc)


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = 'cpu',
    return_predictions: bool = False
) -> Dict:
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate
        dataloader: DataLoader with evaluation data
        device: Device to use
        return_predictions: Whether to return predictions

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    model = model.to(device)

    all_predictions = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)

            _, predicted = outputs.max(1)

            all_predictions.append(predicted.cpu())
            all_targets.append(labels.cpu())
            all_probs.append(probs[:, 1].cpu())  # Probability of positive class

    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    probs = torch.cat(all_probs)

    results = {
        'accuracy': calculate_accuracy(predictions, targets),
        'precision': calculate_precision(predictions, targets),
        'recall': calculate_recall(predictions, targets),
        'f1': calculate_f1_score(predictions, targets),
        'auc': compute_auc(probs, targets)
    }

    if return_predictions:
        results['predictions'] = predictions
        results['targets'] = targets
        results['probabilities'] = probs

    return results


def measure_inference_time(
    model: nn.Module,
    input_tensor: torch.Tensor,
    num_runs: int = 100,
    warmup_runs: int = 10
) -> Tuple[float, float]:
    """
    Measure inference time.

    Args:
        model: Model to measure
        input_tensor: Input tensor for inference
        num_runs: Number of runs to average
        warmup_runs: Number of warmup runs

    Returns:
        Tuple of (average_time_ms, std_time_ms)
    """
    model.eval()
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_tensor)

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(input_tensor)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms

    return np.mean(times), np.std(times)


def get_top_predictions(
    logits: torch.Tensor,
    class_names: List[str],
    top_k: int = 1
) -> List[Dict]:
    """
    Get top predictions with confidence.

    Args:
        logits: Model output logits (batch_size, num_classes)
        class_names: List of class names
        top_k: Number of top predictions to return

    Returns:
        List of dictionaries with class and confidence
    """
    probs = F.softmax(logits, dim=1)
    top_probs, top_indices = probs.topk(top_k, dim=1)

    results = []
    for i in range(logits.size(0)):
        pred = {
            'class': class_names[top_indices[i, 0].item()],
            'confidence': top_probs[i, 0].item()
        }
        results.append(pred)

    return results


def get_misclassified_samples(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> List[int]:
    """
    Get indices of misclassified samples.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels

    Returns:
        List of misclassified sample indices
    """
    misclassified = (predictions != targets).nonzero(as_tuple=True)[0]
    return misclassified.tolist()


def generate_classification_report(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_names: List[str]
) -> Dict:
    """
    Generate classification report.

    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        class_names: List of class names

    Returns:
        Classification report dictionary
    """
    report = {}

    for idx, name in enumerate(class_names):
        # Calculate metrics for this class
        class_mask_pred = predictions == idx
        class_mask_true = targets == idx

        tp = (class_mask_pred & class_mask_true).sum().item()
        fp = (class_mask_pred & ~class_mask_true).sum().item()
        fn = (~class_mask_pred & class_mask_true).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        report[name] = {
            'precision': precision,
            'recall': recall,
            'f1-score': f1,
            'support': class_mask_true.sum().item()
        }

    return report


class GradCAM:
    """Grad-CAM for visualization."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Initialize Grad-CAM.

        Args:
            model: Model to visualize
            target_layer: Layer to compute gradients for
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input image tensor
            class_idx: Class index to visualize

        Returns:
            Heatmap as numpy array
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot)

        # Generate heatmap
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def benchmark_throughput(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    batch_size: int = 32,
    num_batches: int = 100,
    device: str = 'cpu'
) -> float:
    """
    Benchmark model throughput.

    Args:
        model: Model to benchmark
        input_shape: Shape of single input (excluding batch)
        batch_size: Batch size
        num_batches: Number of batches to process
        device: Device to use

    Returns:
        Throughput in samples per second
    """
    model.eval()
    model = model.to(device)

    # Create dummy input
    full_shape = (batch_size,) + input_shape
    dummy_input = torch.randn(full_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Benchmark
    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(num_batches):
            _ = model(dummy_input)

            if device == 'cuda':
                torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    total_samples = batch_size * num_batches

    return total_samples / elapsed


def benchmark_memory(model: nn.Module, input_shape: Tuple[int, ...]) -> Dict:
    """
    Benchmark model memory usage.

    Args:
        model: Model to benchmark
        input_shape: Shape of single input (excluding batch)

    Returns:
        Dictionary with memory information
    """
    # Calculate model size
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())

    total_size = param_size + buffer_size
    size_mb = total_size / (1024 * 1024)

    return {
        'model_size_mb': size_mb,
        'param_count': sum(p.numel() for p in model.parameters()),
        'param_size_bytes': param_size,
        'buffer_size_bytes': buffer_size
    }


def run_evaluation_pipeline(
    model: nn.Module,
    dataloader: DataLoader,
    class_names: List[str],
    device: str = 'cpu',
    save_path: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Run complete evaluation pipeline.

    Args:
        model: Model to evaluate
        dataloader: DataLoader with evaluation data
        class_names: List of class names
        device: Device to use
        save_path: Optional path to save results

    Returns:
        Complete evaluation results
    """
    # Get predictions
    eval_results = evaluate_model(model, dataloader, device, return_predictions=True)

    predictions = eval_results.pop('predictions')
    targets = eval_results.pop('targets')
    probabilities = eval_results.pop('probabilities')

    # Create confusion matrix
    cm = create_confusion_matrix(predictions, targets)

    # Generate classification report
    report = generate_classification_report(predictions, targets, class_names)

    results = {
        'metrics': eval_results,
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }

    # Save if path provided
    if save_path is not None:
        save_path = Path(save_path)
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)

    return results

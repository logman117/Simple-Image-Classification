"""
Image Classification - Cats vs Dogs
CNN with Transfer Learning, Mixed Precision Training, and Bayesian Optimization
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import optuna
from pathlib import Path
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import (
    create_data_loaders, get_class_distribution, get_class_weights,
    CatsDogsDataset, get_train_transforms, get_val_transforms
)
from model import (
    CatsDogsCNN, create_transfer_model, freeze_backbone, unfreeze_backbone,
    save_model, save_checkpoint, get_model_size
)
from trainer import Trainer, EarlyStopping, TrainingHistory
from evaluation import (
    evaluate_model, measure_inference_time, create_confusion_matrix,
    generate_classification_report, run_evaluation_pipeline
)


def setup_device():
    """Setup and display device information."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print("DEVICE INFORMATION")
    print(f"{'='*60}")
    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Enable TF32 for RTX 30/40/50 series
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print("TF32 and cuDNN benchmark enabled")

    return device


def load_data(data_dir: Path, batch_size: int = 32, image_size: int = 224):
    """Load and prepare data."""
    print(f"\n{'='*60}")
    print("DATA LOADING")
    print(f"{'='*60}")

    # Get class distribution
    distribution = get_class_distribution(data_dir)
    print(f"Class distribution: Cat={distribution['cat']}, Dog={distribution['dog']}")

    # Create data loaders with proper multiprocessing
    num_workers = 0 if sys.platform == 'win32' else 4
    pin_memory = torch.cuda.is_available()

    train_loader, val_loader = create_data_loaders(
        data_dir,
        batch_size=batch_size,
        val_split=0.2,
        image_size=image_size,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size}x{image_size}")

    return train_loader, val_loader


def bayesian_optimization(train_loader, val_loader, device, n_trials: int = 20):
    """
    Bayesian optimization for hyperparameter tuning.

    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        device: Device to train on
        n_trials: Number of optimization trials

    Returns:
        Best hyperparameters
    """
    print(f"\n{'='*60}")
    print("BAYESIAN OPTIMIZATION")
    print(f"{'='*60}")
    print(f"Running {n_trials} trials...")

    def objective(trial):
        # Hyperparameters to optimize
        model_type = trial.suggest_categorical('model_type', ['custom', 'resnet18', 'efficientnet_b0'])
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        dropout_rate = trial.suggest_float('dropout_rate', 0.2, 0.6)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

        # Create model
        if model_type == 'custom':
            model = CatsDogsCNN(num_classes=2, dropout_rate=dropout_rate)
        else:
            model = create_transfer_model(model_type, num_classes=2)
            freeze_backbone(model)

        model = model.to(device)

        # Create optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # Create trainer
        trainer = Trainer(
            model,
            optimizer=optimizer,
            device=str(device),
            use_amp=torch.cuda.is_available()
        )

        # Quick training (3 epochs for optimization)
        best_val_acc = 0.0
        for epoch in range(3):
            train_loss, train_acc = trainer.train_one_epoch(train_loader)
            val_loss, val_acc = trainer.validate(val_loader)
            best_val_acc = max(best_val_acc, val_acc)

            # Pruning
            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val_acc

    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner()
    )

    # Optimize
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest trial:")
    print(f"  Value (Val Acc): {study.best_value:.4f}")
    print(f"  Params: {study.best_params}")

    return study.best_params


def train_model(train_loader, val_loader, device, params: dict, epochs: int = 30):
    """
    Train model with best hyperparameters.

    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        device: Device to train on
        params: Best hyperparameters
        epochs: Number of epochs

    Returns:
        Trained model and history
    """
    print(f"\n{'='*60}")
    print("MODEL TRAINING")
    print(f"{'='*60}")

    model_type = params.get('model_type', 'efficientnet_b0')
    lr = params.get('lr', 0.001)
    weight_decay = params.get('weight_decay', 1e-4)
    dropout_rate = params.get('dropout_rate', 0.5)

    # Create model
    if model_type == 'custom':
        model = CatsDogsCNN(num_classes=2, dropout_rate=dropout_rate)
        print("Using custom CNN")
    else:
        model = create_transfer_model(model_type, num_classes=2)
        freeze_backbone(model)
        print(f"Using transfer learning: {model_type}")

    model = model.to(device)

    # Model info
    model_info = get_model_size(model)
    print(f"Total parameters: {model_info['total_params']:,}")
    print(f"Trainable parameters: {model_info['trainable_params']:,}")
    print(f"Model size: {model_info['param_size_mb']:.2f} MB")

    # Optimizer with different LR for backbone vs classifier
    if model_type != 'custom':
        # Fine-tuning strategy: lower LR for backbone
        backbone_params = []
        classifier_params = []

        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'fc' in name or 'classifier' in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)

        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': lr / 10},
            {'params': classifier_params, 'lr': lr}
        ], weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Create trainer
    trainer = Trainer(
        model,
        optimizer=optimizer,
        device=str(device),
        use_amp=torch.cuda.is_available(),
        scheduler_type='cosine',
        epochs=epochs,
        clip_grad_norm=1.0
    )

    # Early stopping
    early_stopping = EarlyStopping(patience=7, min_delta=0.001)

    # Training
    print(f"\nTraining for {epochs} epochs with early stopping...")
    start_time = time.time()

    history = trainer.train(
        train_loader, val_loader,
        epochs=epochs,
        early_stopping=early_stopping,
        verbose=True
    )

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time/60:.2f} minutes")

    # Fine-tune: Unfreeze backbone for last few epochs
    if model_type != 'custom' and history['val_acc'][-1] > 0.90:
        print("\nFine-tuning: Unfreezing backbone...")
        unfreeze_backbone(model)

        # Lower learning rate for fine-tuning
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr / 100

        # Additional epochs
        finetune_history = trainer.train(
            train_loader, val_loader,
            epochs=5,
            verbose=True
        )

        # Merge histories
        for key in history:
            history[key].extend(finetune_history[key])

    return model, history, training_time


def evaluate(model, val_loader, device, class_names=['cat', 'dog']):
    """Evaluate model performance."""
    print(f"\n{'='*60}")
    print("MODEL EVALUATION")
    print(f"{'='*60}")

    # Full evaluation
    results = run_evaluation_pipeline(model, val_loader, class_names, str(device))

    metrics = results['metrics']
    print(f"\nMetrics:")
    print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {metrics['precision']*100:.2f}%")
    print(f"  Recall:    {metrics['recall']*100:.2f}%")
    print(f"  F1 Score:  {metrics['f1']*100:.2f}%")
    print(f"  AUC:       {metrics['auc']:.4f}")

    # Confusion matrix
    cm = np.array(results['confusion_matrix'])
    print(f"\nConfusion Matrix:")
    print(f"              Predicted")
    print(f"              Cat    Dog")
    print(f"  Actual Cat  {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"  Actual Dog  {cm[1,0]:5d}  {cm[1,1]:5d}")

    # Inference time
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    avg_time, std_time = measure_inference_time(model, dummy_input, num_runs=100)
    print(f"\nInference Time: {avg_time:.2f} +/- {std_time:.2f} ms")

    return metrics, avg_time


def plot_results(history: dict, save_path: Path = None):
    """Plot training results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    axes[1].plot([a*100 for a in history['train_acc']], label='Train Acc', color='blue')
    axes[1].plot([a*100 for a in history['val_acc']], label='Val Acc', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=95, color='green', linestyle='--', label='Target (95%)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()


def main():
    """Main training pipeline."""
    print("\n" + "="*60)
    print("CATS VS DOGS IMAGE CLASSIFICATION")
    print("CNN with Transfer Learning & Bayesian Optimization")
    print("="*60)

    # Paths
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data" / "train" / "train"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"

    # Create directories
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # Setup
    device = setup_device()

    # Load data
    train_loader, val_loader = load_data(data_dir, batch_size=32, image_size=224)

    # Bayesian optimization
    n_trials = int(os.environ.get('OPTUNA_TRIALS', 10))
    best_params = bayesian_optimization(train_loader, val_loader, device, n_trials=n_trials)

    # Train with best params
    model, history, training_time = train_model(
        train_loader, val_loader, device, best_params, epochs=30
    )

    # Evaluate
    metrics, inference_time = evaluate(model, val_loader, device)

    # Save model
    save_model(model, models_dir / "best_model.pth")
    print(f"\nModel saved to {models_dir / 'best_model.pth'}")

    # Plot results
    plot_results(history, results_dir / "training_curves.png")

    # Final summary
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Best Hyperparameters: {best_params}")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:       {metrics['accuracy']*100:.2f}%")
    print(f"  Training Time:  {training_time/60:.2f} minutes")
    print(f"  Inference Time: {inference_time:.2f} ms")

    # Check targets
    print(f"\n{'='*60}")
    print("TARGET VERIFICATION")
    print(f"{'='*60}")

    targets_met = 0
    total_targets = 3

    if metrics['accuracy'] >= 0.95:
        print("[PASS] Accuracy >= 95%")
        targets_met += 1
    else:
        print(f"[FAIL] Accuracy: {metrics['accuracy']*100:.2f}% (target: 95%)")

    if training_time <= 30 * 60:
        print("[PASS] Training time <= 30 minutes")
        targets_met += 1
    else:
        print(f"[FAIL] Training time: {training_time/60:.2f} min (target: 30 min)")

    if inference_time <= 10:
        print("[PASS] Inference time <= 10ms")
        targets_met += 1
    else:
        print(f"[FAIL] Inference time: {inference_time:.2f}ms (target: 10ms)")

    print(f"\nTargets met: {targets_met}/{total_targets}")

    return {
        'accuracy': metrics['accuracy'],
        'training_time': training_time,
        'inference_time': inference_time,
        'best_params': best_params
    }


if __name__ == "__main__":
    results = main()

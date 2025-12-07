"""
Model Comparison Script - Compare different architectures on Cats vs Dogs
Tests CNNs vs Vision Transformers vs Swin Transformers
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import time
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import create_data_loaders
from model import create_transfer_model, get_available_models, CatsDogsCNN, get_model_size
from trainer import Trainer, EarlyStopping
from evaluation import evaluate_model, measure_inference_time


def compare_models(
    models_to_test: list,
    data_dir: Path,
    epochs: int = 5,
    batch_size: int = 32
):
    """
    Compare multiple models on the same dataset.

    Args:
        models_to_test: List of model names to compare
        data_dir: Path to data directory
        epochs: Number of epochs for quick comparison
        batch_size: Batch size
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # Load data
    print(f"\nLoading data from {data_dir}...")
    train_loader, val_loader = create_data_loaders(
        data_dir, batch_size=batch_size, val_split=0.2, image_size=224
    )
    print(f"Training: {len(train_loader.dataset)}, Validation: {len(val_loader.dataset)}")

    results = []

    print(f"\n{'='*80}")
    print(f"{'MODEL COMPARISON':^80}")
    print(f"{'='*80}")

    for model_name in models_to_test:
        print(f"\n{'-'*80}")
        print(f"Testing: {model_name}")
        print(f"{'-'*80}")

        try:
            # Create model
            if model_name == 'custom':
                model = CatsDogsCNN(num_classes=2)
            else:
                model = create_transfer_model(model_name, num_classes=2)

            model = model.to(device)

            # Get model info
            model_info = get_model_size(model)
            print(f"  Parameters: {model_info['total_params']:,}")
            print(f"  Size: {model_info['param_size_mb']:.2f} MB")

            # Create trainer
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
            trainer = Trainer(
                model, optimizer=optimizer, device=str(device),
                use_amp=torch.cuda.is_available()
            )

            # Train
            start_time = time.time()
            history = trainer.train(train_loader, val_loader, epochs=epochs, verbose=False)
            train_time = time.time() - start_time

            # Final accuracy
            final_val_acc = history['val_acc'][-1]
            best_val_acc = max(history['val_acc'])

            # Inference time
            model.eval()
            dummy_input = torch.randn(1, 3, 224, 224).to(device)
            avg_inference, std_inference = measure_inference_time(model, dummy_input, num_runs=50)

            # Store results
            result = {
                'model': model_name,
                'params': model_info['total_params'],
                'size_mb': model_info['param_size_mb'],
                'final_acc': final_val_acc * 100,
                'best_acc': best_val_acc * 100,
                'train_time': train_time,
                'inference_ms': avg_inference,
                'category': get_model_category(model_name)
            }
            results.append(result)

            print(f"  Final Accuracy: {final_val_acc*100:.2f}%")
            print(f"  Best Accuracy:  {best_val_acc*100:.2f}%")
            print(f"  Training Time:  {train_time:.1f}s")
            print(f"  Inference:      {avg_inference:.2f}ms")

            # Clear GPU memory
            del model, trainer
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR: {str(e)}")
            results.append({
                'model': model_name,
                'params': 0,
                'size_mb': 0,
                'final_acc': 0,
                'best_acc': 0,
                'train_time': 0,
                'inference_ms': 0,
                'category': 'error',
                'error': str(e)
            })

    # Print summary table
    print_summary_table(results)

    return results


def get_model_category(model_name: str) -> str:
    """Get the category of a model."""
    if model_name == 'custom':
        return 'Custom CNN'
    elif 'vit' in model_name.lower() and 'conv' not in model_name.lower():
        return 'Vision Transformer'
    elif 'swin' in model_name.lower():
        return 'Swin Transformer'
    elif 'maxvit' in model_name.lower():
        return 'Hybrid (MaxViT)'
    elif 'deit' in model_name.lower():
        return 'DeiT'
    elif 'beit' in model_name.lower():
        return 'BEiT'
    else:
        return 'CNN'


def print_summary_table(results: list):
    """Print a formatted summary table of results."""
    print(f"\n{'='*100}")
    print(f"{'SUMMARY RESULTS':^100}")
    print(f"{'='*100}")

    # Sort by best accuracy
    sorted_results = sorted(results, key=lambda x: x['best_acc'], reverse=True)

    print(f"\n{'Model':<25} {'Category':<18} {'Params':>12} {'Size':>8} {'Acc':>8} {'Time':>8} {'Infer':>8}")
    print(f"{'-'*25} {'-'*18} {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for r in sorted_results:
        if r.get('error'):
            print(f"{r['model']:<25} {'ERROR':<18}")
        else:
            params_str = f"{r['params']/1e6:.1f}M" if r['params'] > 1e6 else f"{r['params']/1e3:.1f}K"
            print(f"{r['model']:<25} {r['category']:<18} {params_str:>12} {r['size_mb']:>6.1f}MB "
                  f"{r['best_acc']:>6.2f}% {r['train_time']:>6.1f}s {r['inference_ms']:>6.2f}ms")

    # Print category averages
    print(f"\n{'='*100}")
    print(f"{'CATEGORY AVERAGES':^100}")
    print(f"{'='*100}")

    categories = {}
    for r in results:
        if not r.get('error') and r['best_acc'] > 0:
            cat = r['category']
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(r)

    print(f"\n{'Category':<25} {'Models':>8} {'Avg Acc':>10} {'Avg Params':>15} {'Avg Infer':>12}")
    print(f"{'-'*25} {'-'*8} {'-'*10} {'-'*15} {'-'*12}")

    for cat, models in sorted(categories.items(), key=lambda x: np.mean([m['best_acc'] for m in x[1]]), reverse=True):
        avg_acc = np.mean([m['best_acc'] for m in models])
        avg_params = np.mean([m['params'] for m in models])
        avg_infer = np.mean([m['inference_ms'] for m in models])
        params_str = f"{avg_params/1e6:.1f}M" if avg_params > 1e6 else f"{avg_params/1e3:.1f}K"
        print(f"{cat:<25} {len(models):>8} {avg_acc:>8.2f}% {params_str:>15} {avg_infer:>10.2f}ms")


def quick_comparison():
    """Quick comparison with a few representative models."""
    models_to_test = [
        # CNNs
        'resnet18',
        'efficientnet_b0',
        'mobilenet_v3_small',
        'convnext_tiny',
        # Vision Transformers
        'vit_b_16',
        'swin_t',
        # Custom
        'custom',
    ]

    data_dir = Path(__file__).parent / "data" / "train" / "train"
    return compare_models(models_to_test, data_dir, epochs=3, batch_size=32)


def full_comparison():
    """Full comparison with many models."""
    models_to_test = [
        # CNNs - Small
        'resnet18',
        'mobilenet_v3_small',
        'efficientnet_b0',
        'regnet_y_400mf',
        # CNNs - Medium
        'resnet50',
        'mobilenet_v3_large',
        'efficientnet_b1',
        'convnext_tiny',
        'densenet121',
        # CNNs - Large
        'efficientnet_v2_s',
        'convnext_small',
        # Vision Transformers
        'vit_b_16',
        'vit_b_32',
        # Swin Transformers
        'swin_t',
        'swin_s',
        'swin_v2_t',
        # Hybrid
        'maxvit_t',
        # Custom
        'custom',
    ]

    data_dir = Path(__file__).parent / "data" / "train" / "train"
    return compare_models(models_to_test, data_dir, epochs=5, batch_size=32)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Compare image classification models')
    parser.add_argument('--mode', choices=['quick', 'full'], default='quick',
                       help='Comparison mode: quick (7 models, 3 epochs) or full (18 models, 5 epochs)')
    parser.add_argument('--models', nargs='+', help='Specific models to test')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--list', action='store_true', help='List available models')

    args = parser.parse_args()

    if args.list:
        print("\nAvailable Models:")
        print("="*50)
        available = get_available_models()
        for category, models in available.items():
            print(f"\n{category.upper()}:")
            for m in models:
                print(f"  - {m}")
        sys.exit(0)

    if args.models:
        data_dir = Path(__file__).parent / "data" / "train" / "train"
        epochs = args.epochs or 5
        compare_models(args.models, data_dir, epochs=epochs)
    elif args.mode == 'full':
        full_comparison()
    else:
        quick_comparison()

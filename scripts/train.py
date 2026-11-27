"""
CLI script to train TrafficSignCNN on GTSRB.
Usage:
    python scripts/train.py [--epochs 15] [--lr 0.001] [--batch-size 64]
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.config import (
    DEVICE,
    NUM_CLASSES,
    NUM_EPOCHS,
    LEARNING_RATE,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    OUTPUTS_DIR
)
from src.model import TrafficSignCNN, count_parameters
from src.dataset import get_gtsrb_datasets, get_dataloaders
from src.train import train_model
from src.visualize import plot_history


def main():
    parser = argparse.ArgumentParser(description="Train TrafficSignCNN on GTSRB")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--checkpoint", type=str, default="best_traffic_sign_cnn.pt", help="Checkpoint filename")
    args = parser.parse_args()

    print("==================================================")
    print("   GTSRB Traffic Sign Recognition - Training Pipeline")
    print("==================================================")

    # 1. Load Data
    print("Loading datasets...")
    train_ds, val_ds, test_ds = get_gtsrb_datasets()
    train_loader, val_loader, _ = get_dataloaders(
        train_ds, val_ds, test_ds, batch_size=args.batch_size
    )
    print(f"Dataset ready: {len(train_ds)} train, {len(val_ds)} val samples.")

    # 2. Instantiate Model
    model = TrafficSignCNN(num_classes=NUM_CLASSES)
    print(f"Model: TrafficSignCNN with {count_parameters(model):,} parameters.")

    # 3. Train
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        device=DEVICE,
        checkpoint_name=args.checkpoint
    )

    # 4. Save Learning Curves
    history_plot_path = OUTPUTS_DIR / "training_curves.png"
    plot_history(history, save_path=str(history_plot_path))
    print(f"Learning curves saved to: {history_plot_path}")


if __name__ == "__main__":
    main()

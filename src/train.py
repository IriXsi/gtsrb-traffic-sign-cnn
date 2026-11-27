"""
Training loop and validation procedures for GTSRB Traffic Sign CNN.
Strictly grounded in the training principles of AIML302 (Labs 5 & 8):
- Epoch-wise forward, loss calculation, backward propagation, optimizer step
- Gradient zeroing before each backward pass
- Model train/eval mode toggling
- Tracking train & validation metrics
- Checkpointing the best model
"""

import time
from typing import Dict, List, Tuple
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import (
    DEVICE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CHECKPOINT_DIR
)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device = DEVICE
) -> Tuple[float, float]:
    """
    Executes one full training epoch over the dataset.
    Returns:
        (avg_loss, accuracy_percentage)
    """
    model.train()  # Enable dropout and batchnorm updating
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # 1. Forward pass
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        # 2. Backward pass & optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 3. Running statistics
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device = DEVICE
) -> Tuple[float, float]:
    """
    Evaluates the model on validation or test set without computing gradients.
    Returns:
        (avg_loss, accuracy_percentage)
    """
    model.eval()  # Disable dropout, freeze batchnorm statistics
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total if total > 0 else 0.0
    avg_acc = (correct / total * 100.0) if total > 0 else 0.0
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    device: torch.device = DEVICE,
    checkpoint_name: str = "best_traffic_sign_cnn.pt"
) -> Dict[str, List[float]]:
    """
    Complete training orchestrator with validation checks, learning rate decay,
    and automatic best model checkpointing.
    """
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    best_val_acc = 0.0
    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    print(f"\n==================================================")
    print(f" Starting CNN Training: {num_epochs} Epochs on {device}")
    print(f" Initial LR: {learning_rate} | Optimizer: Adam")
    print(f"==================================================")

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        elapsed = time.time() - t0

        # Update scheduler based on validation accuracy
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Checkpoint if best model so far
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss
            }, checkpoint_path)
            tag = " [SAVED BEST]"
        else:
            tag = ""

        print(
            f"Epoch {epoch:2d}/{num_epochs:2d} ({elapsed:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc:5.2f}% | "
            f"Val Loss: {val_loss:.4f} - Acc: {val_acc:5.2f}%{tag}"
        )

    total_time = time.time() - start_time
    print(f"==================================================")
    print(f" Training Complete in {total_time/60:.2f} mins.")
    print(f" Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f" Best Weights Saved To: {checkpoint_path}")
    print(f"==================================================\n")

    return history

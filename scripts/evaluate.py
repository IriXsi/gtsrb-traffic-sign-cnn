"""
CLI script to evaluate a trained TrafficSignCNN on GTSRB test set.
Computes overall accuracy, per-class metrics, confusion matrix,
confident error cases, and generates autonomous driving safety audit plots.
Usage:
    python scripts/evaluate.py [--checkpoint checkpoints/best_traffic_sign_cnn.pt]
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from sklearn.metrics import confusion_matrix

from src.config import (
    DEVICE,
    NUM_CLASSES,
    SIGN_CLASSES,
    CHECKPOINT_DIR,
    OUTPUTS_DIR
)
from src.model import TrafficSignCNN
from src.dataset import get_gtsrb_datasets, get_dataloaders
from src.evaluate import (
    get_predictions,
    per_class_accuracy,
    print_evaluation_summary
)
from src.visualize import (
    plot_confusion_matrix,
    plot_per_class_accuracy,
    plot_misclassified_examples
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate TrafficSignCNN on GTSRB")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "best_traffic_sign_cnn.pt"),
        help="Path to saved model checkpoint"
    )
    args = parser.parse_args()

    # 1. Load Data
    _, _, test_ds = get_gtsrb_datasets()
    _, _, test_loader = get_dataloaders(test_ds, test_ds, test_ds, batch_size=64)

    # 2. Load Model
    model = TrafficSignCNN(num_classes=NUM_CLASSES)
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {ckpt_path}")
    else:
        print(f"Notice: Checkpoint not found at {ckpt_path}. Evaluating initial weights.")

    model.to(DEVICE)

    # 3. Predict on Test Set
    y_true, y_pred, y_prob = get_predictions(model, test_loader, device=DEVICE)

    # 4. Print Summary Report & Safety Audit
    print_evaluation_summary(y_true, y_pred, y_prob, SIGN_CLASSES)

    # 5. Generate and Save Plots
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, SIGN_CLASSES, save_path=str(cm_path))

    accs = per_class_accuracy(y_true, y_pred, NUM_CLASSES)
    per_class_path = OUTPUTS_DIR / "per_class_accuracy.png"
    plot_per_class_accuracy(accs, SIGN_CLASSES, save_path=str(per_class_path))

    misclassified_idx = (y_true != y_pred).nonzero()[0].tolist()
    if misclassified_idx:
        errors_path = OUTPUTS_DIR / "misclassified_examples.png"
        plot_misclassified_examples(
            test_ds, misclassified_idx, y_true, y_pred, y_prob, SIGN_CLASSES, n=8, save_path=str(errors_path)
        )

    print(f"All evaluation plots saved to directory: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()

"""
Visualization utilities for GTSRB Traffic Sign Analysis.
Faithfully follows AIML302 Lab 7 and Lab 8 visualization patterns:
- Image tensor un-normalization and grid display
- Class distribution and imbalance analysis
- Learning curves (Loss & Accuracy)
- Confusion Matrix & Per-Class Accuracy charts
- Misclassified signs inspection & high-confidence mistakes
- Feature map visualizer (CNN explainability)
"""

from typing import List, Optional, Dict
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from .config import MEAN, STD, OUTPUTS_DIR


def to_image(tensor_image: torch.Tensor) -> np.ndarray:
    """
    Converts a normalized PyTorch tensor (C, H, W) back to a displayable NumPy image (H, W, C) in [0, 1].
    Inverse transform of Normalize(mean, std).
    """
    img = tensor_image.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * STD[c] + MEAN[c]
    img = img.clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def plot_sample_images(
    dataset,
    class_names: List[str],
    n: int = 12,
    cols: int = 4,
    save_path: Optional[str] = None
):
    """Displays a grid of sample traffic signs with their human-readable labels."""
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.0))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    for i in range(n):
        img, label = dataset[i]
        axes[i].imshow(to_image(img))
        name = class_names[label] if label < len(class_names) else f"Class {label}"
        # Wrap long names for clean display
        short_name = (name[:22] + "..") if len(name) > 24 else name
        axes[i].set_title(f"[{label}] {short_name}", fontsize=9, pad=4)
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle("GTSRB Sample Traffic Signs", fontsize=14, y=0.98)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_class_distribution(
    labels: List[int],
    class_names: List[str],
    title: str = "GTSRB Class Distribution (Imbalance Analysis)",
    save_path: Optional[str] = None
):
    """
    Visualizes the count of images per class.
    Crucial for identifying severe class imbalance in GTSRB (e.g. 2000+ speed limit vs 200 curve signs).
    """
    counts = np.bincount(labels, minlength=len(class_names))
    classes = np.arange(len(class_names))

    plt.figure(figsize=(15, 5))
    bars = plt.bar(classes, counts, color="steelblue", edgecolor="black", alpha=0.85)
    
    # Highlight highest and lowest classes
    max_idx = np.argmax(counts)
    min_idx = np.argmin(counts)
    bars[max_idx].set_color("crimson")
    bars[min_idx].set_color("gold")

    plt.title(f"{title}\n(Red = Most frequent: Class {max_idx}, Gold = Least frequent: Class {min_idx})", fontsize=12)
    plt.xlabel("Class ID (0 - 42)")
    plt.ylabel("Number of Samples")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_history(history: Dict[str, List[float]], save_path: Optional[str] = None):
    """
    Plots training and validation loss & accuracy curves over epochs.
    Matches AIML302 Lab 8 standard format.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(13, 4.5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="dodgerblue", lw=2)
    plt.plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="crimson", lw=2)
    plt.title("Cross-Entropy Loss vs. Epochs", fontsize=12)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy", color="dodgerblue", lw=2)
    plt.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy", color="crimson", lw=2)
    plt.title("Accuracy vs. Epochs", fontsize=12)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: bool = True,
    save_path: Optional[str] = None
):
    """
    Plots a high-resolution confusion matrix heatmap.
    Normalizes by row to inspect recall per sign class.
    """
    if normalize:
        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
    else:
        cm_norm = cm

    plt.figure(figsize=(14, 12))
    plt.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.title("Normalized Confusion Matrix (GTSRB 43 Classes)", fontsize=14, pad=12)
    plt.colorbar(fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, [f"{i}" for i in ticks], rotation=90, fontsize=8)
    plt.yticks(ticks, [f"{i}: {name[:20]}" for i, name in enumerate(class_names)], fontsize=7)
    plt.xlabel("Predicted Class ID", fontsize=11, labelpad=8)
    plt.ylabel("True Class ID & Name", fontsize=11, labelpad=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_per_class_accuracy(
    accuracies: List[float],
    class_names: List[str],
    save_path: Optional[str] = None
):
    """
    Horizontal bar chart of per-class accuracy sorted from lowest to highest.
    Exposes dangerous vulnerabilities (low recall classes).
    """
    sorted_indices = np.argsort(accuracies)
    sorted_accs = [accuracies[i] * 100 for i in sorted_indices]
    sorted_names = [f"[{i}] {class_names[i]}" for i in sorted_indices]

    plt.figure(figsize=(10, 14))
    colors = ["crimson" if a < 85 else "forestgreen" for a in sorted_accs]
    bars = plt.barh(range(len(sorted_names)), sorted_accs, color=colors, alpha=0.85)
    plt.yticks(range(len(sorted_names)), sorted_names, fontsize=8)
    plt.xlabel("Accuracy (%)", fontsize=11)
    plt.title("GTSRB Per-Class Accuracy (Sorted)\nRed: <85% (Safety Risk for AVs) | Green: >=85%", fontsize=13)
    plt.axvline(85, color="black", linestyle="--", alpha=0.7, label="Safety Threshold (85%)")
    plt.xlim(0, 105)
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_misclassified_examples(
    dataset,
    indices: List[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    class_names: List[str],
    n: int = 8,
    save_path: Optional[str] = None
):
    """
    Visualizes misclassified sign examples showing:
    - Image
    - True label
    - False predicted label
    - Softmax confidence of the error (revealing dangerous overconfident failures)
    """
    n = min(n, len(indices))
    if n == 0:
        print("No misclassified examples to display!")
        return

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.8))
    if n == 1:
        axes = [axes]

    for k in range(n):
        idx = indices[k]
        img, _ = dataset[idx]
        axes[k].imshow(to_image(img))
        true_name = class_names[y_true[idx]]
        pred_name = class_names[y_pred[idx]]
        conf = y_prob[idx, y_pred[idx]] * 100 if y_prob is not None else 0

        title = f"True: [{y_true[idx]}]\n{true_name[:15]}\n\nPred: [{y_pred[idx]}]\n{pred_name[:15]}\nConf: {conf:.1f}%"
        axes[k].set_title(title, fontsize=8, color="crimson")
        axes[k].axis("off")

    plt.suptitle("Sample Misclassified Traffic Signs (Error Analysis)", fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_feature_maps(
    feature_map_tensor: torch.Tensor,
    layer_name: str = "Block 1 Conv",
    num_filters: int = 16,
    save_path: Optional[str] = None
):
    """
    Visualizes internal CNN activations/feature maps as taught in AIML302 Lab 7.
    Shows the hierarchical edge, corner, and color filter responses.
    """
    # feature_map_tensor: (1, C, H, W)
    fmaps = feature_map_tensor.detach().cpu().squeeze(0)  # (C, H, W)
    num_filters = min(num_filters, fmaps.shape[0])
    cols = 4
    rows = (num_filters + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = axes.flatten()

    for i in range(num_filters):
        fmap = fmaps[i].numpy()
        axes[i].imshow(fmap, cmap="viridis")
        axes[i].set_title(f"Filter {i+1}", fontsize=8)
        axes[i].axis("off")

    for j in range(num_filters, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Learned Feature Maps: {layer_name}", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

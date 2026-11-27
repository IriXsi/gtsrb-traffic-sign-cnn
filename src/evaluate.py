"""
Comprehensive Evaluation and Error Analysis for GTSRB Traffic Sign CNN.
Implements the core analytical tasks:
1. Overall accuracy and test loss
2. Per-class accuracy computation (revealing vulnerabilities due to class imbalance)
3. Confusion matrix extraction
4. Most confused sign pairs identification
5. Confident mistakes analysis (high-confidence failures)
6. Autonomous Vehicle (AV) Safety Risk Assessment & categorization
"""

from typing import Tuple, List, Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from .config import DEVICE, SIGN_CLASSES, SIGN_CATEGORIES


def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = DEVICE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs forward inference across the DataLoader.
    
    Returns:
        y_true: Ground truth labels (N,)
        y_pred: Predicted class labels (N,)
        y_prob: Softmax probability distribution over all 43 classes (N, 43)
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_labels.append(labels.cpu())
            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    y_prob = torch.cat(all_probs).numpy()

    return y_true, y_pred, y_prob


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = len(SIGN_CLASSES)
) -> List[float]:
    """
    Computes accuracy (recall) individually for each of the 43 traffic sign classes.
    As demonstrated in AIML302 Lab 8.
    """
    accuracies = []
    for c in range(num_classes):
        mask = (y_true == c)
        if mask.sum() > 0:
            acc = float((y_pred[mask] == c).sum() / mask.sum())
        else:
            acc = 0.0
        accuracies.append(acc)
    return accuracies


def find_most_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = SIGN_CLASSES,
    top_k: int = 10
) -> List[Dict]:
    """
    Identifies pairs of sign classes that the CNN confuses most frequently.
    Excludes correct predictions (diagonal).
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)  # zero out correct matches

    pairs = []
    flat_indices = np.argsort(cm.ravel())[::-1]

    for idx in flat_indices[:top_k]:
        true_cls = idx // len(class_names)
        pred_cls = idx % len(class_names)
        count = int(cm[true_cls, pred_cls])
        if count == 0:
            break

        total_true_instances = int((y_true == true_cls).sum())
        error_rate = (count / total_true_instances * 100) if total_true_instances > 0 else 0

        pairs.append({
            "true_id": true_cls,
            "true_name": class_names[true_cls],
            "pred_id": pred_cls,
            "pred_name": class_names[pred_cls],
            "count": count,
            "error_percentage": error_rate
        })

    return pairs


def find_confident_mistakes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    min_confidence: float = 0.85
) -> List[int]:
    """
    Finds sample indices where the network was WRONG yet extremely CONFIDENT.
    These are the most perilous failure modes for autonomous vehicles.
    """
    misclassified_mask = (y_true != y_pred)
    max_probs = y_prob.max(axis=1)
    confident_error_mask = misclassified_mask & (max_probs >= min_confidence)
    indices = np.where(confident_error_mask)[0]
    # Sort by descending confidence
    sorted_order = np.argsort(max_probs[indices])[::-1]
    return indices[sorted_order].tolist()


def evaluate_autonomous_driving_safety(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = SIGN_CLASSES
) -> Dict[str, any]:
    """
    Classifies errors into safety risk categories for self-driving vehicles:
    
    1. CRITICAL:
       - Stop sign (14) or Yield (13) missed or misclassified as Priority / Proceed
       - No Entry (17) or No Vehicles (15) missed
       - Speed limit under-recognized by > 30 km/h (e.g. 30 mistaken for 80 or 100)
    2. HIGH:
       - Warning signs (pedestrians, children, road work, sharp curve) missed
       - Mandatory directional arrow reversed (e.g., Turn Right confused with Turn Left)
    3. MODERATE:
       - Confusing closely adjacent speed limits (e.g. 70 vs 80)
       - Confusing end-of-limit variants
    """
    misclassified_idx = np.where(y_true != y_pred)[0]
    critical_errors = []
    high_risk_errors = []
    moderate_errors = []

    for idx in misclassified_idx:
        t = y_true[idx]
        p = y_pred[idx]

        # Stop / Yield / No-Entry failure
        if t in [13, 14, 17] and p not in [13, 14, 17]:
            critical_errors.append((idx, t, p, "Missed Stop/Yield/No-Entry sign -> Collision Hazard"))
        # Dangerous Speed limit confusion (e.g. 30 -> 80)
        elif t in [0, 1, 2] and p in [4, 5, 7, 8]:
            critical_errors.append((idx, t, p, f"Low speed limit ({class_names[t]}) read as High speed ({class_names[p]}) -> Severe Overspeed"))
        # Warning signs missed
        elif t in [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]:
            high_risk_errors.append((idx, t, p, f"Hazard/Warning sign ({class_names[t]}) misclassified"))
        # Directional reversal
        elif (t == 33 and p == 34) or (t == 34 and p == 33) or (t == 38 and p == 39) or (t == 39 and p == 38):
            high_risk_errors.append((idx, t, p, f"Opposite turn direction command ({class_names[t]} vs {class_names[p]})"))
        else:
            moderate_errors.append((idx, t, p, "Secondary or closely-related misclassification"))

    return {
        "total_misclassifications": len(misclassified_idx),
        "critical_count": len(critical_errors),
        "high_risk_count": len(high_risk_errors),
        "moderate_count": len(moderate_errors),
        "critical_samples": critical_errors,
        "high_risk_samples": high_risk_errors
    }


def print_evaluation_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = SIGN_CLASSES
):
    """Prints a structured academic analysis report."""
    total = len(y_true)
    correct = (y_true == y_pred).sum()
    overall_acc = (correct / total) * 100.0

    print("\n" + "=" * 65)
    print("      GTSRB CNN MODEL EVALUATION & SAFETY AUDIT REPORT")
    print("=" * 65)
    print(f"Total Test Samples:        {total:,}")
    print(f"Correct Predictions:       {correct:,}")
    print(f"Misclassified Samples:     {total - correct:,}")
    print(f"Overall Test Accuracy:     {overall_acc:.2f}%\n")

    # Per-class summary
    accs = per_class_accuracy(y_true, y_pred, len(class_names))
    sorted_order = np.argsort(accs)

    print("--- Bottom 5 Most Vulnerable Classes (Lowest Recall) ---")
    for rank, idx in enumerate(sorted_order[:5], 1):
        count = (y_true == idx).sum()
        print(f" {rank}. [{idx:2d}] {class_names[idx]:<36} : {accs[idx]*100:5.1f}% (N={count})")

    print("\n--- Top 5 Most Confused Sign Pairs ---")
    confused_pairs = find_most_confused_pairs(y_true, y_pred, class_names, top_k=5)
    for i, pair in enumerate(confused_pairs, 1):
        print(
            f" {i}. True: [{pair['true_id']:2d}] {pair['true_name']:<24} -> "
            f"Pred: [{pair['pred_id']:2d}] {pair['pred_name']:<24} "
            f"| Errors: {pair['count']} ({pair['error_percentage']:.1f}%)"
        )

    # Confident mistakes
    conf_mistakes = find_confident_mistakes(y_true, y_pred, y_prob, min_confidence=0.85)
    print(f"\n--- Confident Failures (Softmax Confidence >= 85%) ---")
    print(f"Count of Overconfident Errors: {len(conf_mistakes)}")

    # Safety Audit
    safety_audit = evaluate_autonomous_driving_safety(y_true, y_pred, class_names)
    print(f"\n--- Self-Driving Vehicle Safety Risk Breakdown ---")
    print(f"  CRITICAL Errors (Collision / Overspeed Danger):  {safety_audit['critical_count']}")
    print(f"  HIGH-RISK Errors (Missed Hazards / Reversed Turn): {safety_audit['high_risk_count']}")
    print(f"  MODERATE Errors (Inter-Speed or Minor End Limits): {safety_audit['moderate_count']}")
    print("=" * 65 + "\n")

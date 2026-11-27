"""
GTSRB Traffic Sign CNN Package.
Based on AIML302 Deep Learning principles.
"""

from .config import (
    SIGN_CLASSES,
    SIGN_CATEGORIES,
    NUM_CLASSES,
    IMAGE_SIZE,
    DEVICE,
    DATA_DIR,
    CHECKPOINT_DIR,
    OUTPUTS_DIR
)
from .model import TrafficSignCNN, count_parameters
from .dataset import get_gtsrb_datasets, get_dataloaders, get_transforms
from .train import train_one_epoch, evaluate, train_model
from .evaluate import (
    get_predictions,
    per_class_accuracy,
    find_most_confused_pairs,
    find_confident_mistakes,
    evaluate_autonomous_driving_safety,
    print_evaluation_summary
)
from .visualize import (
    to_image,
    plot_sample_images,
    plot_class_distribution,
    plot_history,
    plot_confusion_matrix,
    plot_per_class_accuracy,
    plot_misclassified_examples,
    plot_feature_maps
)

"""
Configuration and constants for GTSRB Traffic Sign Classification.
AIML302 Deep Learning & Neural Networks principles.
"""

from pathlib import Path
import torch

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Ensure output directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Hardware Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42

# Image and Model Hyperparameters
NUM_CLASSES = 43
IMAGE_SIZE = (32, 32)
CHANNELS = 3

BATCH_SIZE = 64
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Normalization parameters (ImageNet-style or empirical GTSRB RGB means)
MEAN = [0.3403, 0.3121, 0.3214]
STD = [0.2724, 0.2608, 0.2669]

# Full 43 GTSRB Human-Readable Class Mapping
SIGN_CLASSES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 metric tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons"
]

# Sign Category groupings for safety & error impact analysis
SIGN_CATEGORIES = {
    "Speed Limits": [0, 1, 2, 3, 4, 5, 7, 8],
    "Derestriction / End": [6, 32, 41, 42],
    "Prohibitory / Regulatory": [9, 10, 15, 16, 17],
    "Priority / Right of Way": [11, 12, 13, 14],
    "Danger / Warning": [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "Mandatory / Directional": [33, 34, 35, 36, 37, 38, 39, 40]
}

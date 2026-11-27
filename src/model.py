"""
Traffic Sign Recognition Convolutional Neural Network (CNN).
Based on the CNN design principles from AIML302 (Labs 7 & 8):
- Hierarchical feature learning: low-level edges -> intermediate shapes -> high-level sign patterns
- Spatial reduction via 2x2 Max Pooling
- Regularization via Batch Normalization and Dropout
- Clean modular forward pass with feature extraction hooks for interpretability
"""

import torch
import torch.nn as nn


class TrafficSignCNN(nn.Module):
    """
    A 5-layer Convolutional Neural Network tailored for 32x32 GTSRB traffic sign images.
    
    Architecture:
    -------------
    Input: (B, 3, 32, 32)
    Block 1:
      - Conv2d(3, 32, kernel=3, pad=1) + BatchNorm2d + ReLU
      - Conv2d(32, 32, kernel=3, pad=1) + BatchNorm2d + ReLU
      - MaxPool2d(2, 2) -> (B, 32, 16, 16)
      - Dropout(0.2)
    Block 2:
      - Conv2d(32, 64, kernel=3, pad=1) + BatchNorm2d + ReLU
      - Conv2d(64, 64, kernel=3, pad=1) + BatchNorm2d + ReLU
      - MaxPool2d(2, 2) -> (B, 64, 8, 8)
      - Dropout(0.2)
    Block 3:
      - Conv2d(64, 128, kernel=3, pad=1) + BatchNorm2d + ReLU
      - MaxPool2d(2, 2) -> (B, 128, 4, 4)
      - Dropout(0.3)
    Classifier:
      - Flatten -> (B, 128 * 4 * 4 = 2048)
      - Linear(2048, 256) + BatchNorm1d + ReLU + Dropout(0.4)
      - Linear(256, 43) -> Logits
    """

    def __init__(self, num_classes: int = 43, dropout_rate: float = 0.2):
        super().__init__()

        # Conv Block 1: Input (3, 32, 32) -> Output (32, 16, 16)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate)
        )

        # Conv Block 2: Input (32, 16, 16) -> Output (64, 8, 8)
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate)
        )

        # Conv Block 3: Input (64, 8, 8) -> Output (128, 4, 4)
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate + 0.1)
        )

        # Fully Connected Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning raw class logits."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        logits = self.classifier(x)
        return logits

    def extract_feature_maps(self, x: torch.Tensor) -> dict:
        """
        Extract intermediate feature maps after each block.
        Useful for inspecting what the CNN learns (edges, textures, shapes).
        As practiced in AIML302 Lab 7.
        """
        maps = {}
        x1 = self.block1(x)
        maps["block1"] = x1
        x2 = self.block2(x1)
        maps["block2"] = x2
        x3 = self.block3(x2)
        maps["block3"] = x3
        return maps


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check
    model = TrafficSignCNN()
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    print("Model Sanity Check:")
    print(f"  Input Shape:  {dummy.shape}")
    print(f"  Output Shape: {out.shape} (Expected: [4, 43])")
    print(f"  Trainable Parameters: {count_parameters(model):,}")
    assert out.shape == (4, 43), "Output shape mismatch!"
    print("  Sanity check passed successfully.")

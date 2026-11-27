"""
Quick demo inference script for GTSRB Traffic Sign CNN.
Loads a checkpoint (or untrained model if no checkpoint is available),
runs inference on a sign image, outputs predicted class, probabilities,
and human-readable sign interpretation.
"""

import sys
import argparse
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image

from src.config import DEVICE, SIGN_CLASSES, CHECKPOINT_DIR, MEAN, STD, IMAGE_SIZE
from src.model import TrafficSignCNN


def predict_image(image_path: str, checkpoint_path: str = None):
    # Load model
    model = TrafficSignCNN()
    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint from: {checkpoint_path}")
    else:
        print("Note: Running with initialized model weights (no trained checkpoint specified).")

    model.to(DEVICE)
    model.eval()

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    pil_img = Image.open(image_path).convert("RGB")
    tensor_img = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor_img)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top5_probs, top5_indices = torch.topk(probs, 5)

    print(f"\n==========================================")
    print(f" Prediction for: {image_path}")
    print(f"==========================================")
    print(f"Top 1 Prediction: [{top5_indices[0].item()}] {SIGN_CLASSES[top5_indices[0].item()]}")
    print(f"Confidence:       {top5_probs[0].item() * 100:.2f}%\n")
    print("Top 5 Candidates:")
    for rank, (idx, prob) in enumerate(zip(top5_indices, top5_probs), 1):
        print(f"  {rank}. [{idx.item():2d}] {SIGN_CLASSES[idx.item()]:<35} : {prob.item() * 100:5.2f}%")
    print("==========================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict GTSRB traffic sign from image")
    parser.add_argument("--image", type=str, help="Path to input sign image")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "best_traffic_sign_cnn.pt"), help="Path to saved model checkpoint")
    args = parser.parse_args()

    if args.image:
        predict_image(args.image, args.checkpoint)
    else:
        print("Usage: python demo_infer.py --image <path_to_image> [--checkpoint <path_to_ckpt>]")

"""
Dataset loading, transforms, and splits for the GTSRB dataset.
Based on AIML302 data pipeline principles:
- Robust train / validation / test splits
- Domain-appropriate data augmentation (subtle rotations, color jitter for lighting variation)
- Proper tensor normalization
"""

from typing import Tuple, Optional
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
from PIL import Image

from .config import (
    DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    MEAN,
    STD,
    RANDOM_SEED,
    SIGN_CLASSES
)


def get_transforms(augment: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns train and evaluation transforms.
    
    Data Augmentation rationale for Autonomous Driving (AIML302 Lab 9):
    - Traffic signs can be viewed from slight angles -> RandomRotation (-10 to 10 deg)
    - Scale/translation varies as vehicle approaches -> RandomAffine (translate=0.08, scale=0.95-1.05)
    - Lighting varies dramatically (sun, shadows, twilight) -> ColorJitter
    """
    eval_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    if augment:
        train_transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])
    else:
        train_transform = eval_transform

    return train_transform, eval_transform


class SyntheticGTSRB(Dataset):
    """
    A synthetic stand-in dataset for GTSRB used for fast offline testing,
    continuous integration, and code verification when the ~600MB dataset is not yet downloaded.
    Generates mock traffic sign images with random shapes and labels in [0, 42].
    """
    def __init__(self, num_samples: int = 500, transform: Optional[transforms.Compose] = None):
        super().__init__()
        self.num_samples = num_samples
        self.transform = transform
        # Deterministic generation for consistency
        g = torch.Generator().manual_seed(RANDOM_SEED)
        self.labels = torch.randint(0, len(SIGN_CLASSES), (num_samples,), generator=g).tolist()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Create a synthetic 32x32 RGB PIL Image
        # Distinct pattern based on label to simulate features
        label = self.labels[idx]
        img_arr = torch.zeros(3, 32, 32)
        # Background color variation
        img_arr[0] = (label * 6) % 255 / 255.0
        img_arr[1] = (label * 13) % 255 / 255.0
        img_arr[2] = 1.0 - img_arr[0]
        # Inner square feature
        img_arr[:, 8:24, 8:24] = 0.8
        
        pil_img = transforms.ToPILImage()(img_arr)
        if self.transform:
            img_tensor = self.transform(pil_img)
        else:
            img_tensor = transforms.ToTensor()(pil_img)

        return img_tensor, label


def get_gtsrb_datasets(
    data_dir=DATA_DIR,
    val_ratio: float = 0.15,
    download: bool = True,
    use_synthetic_fallback: bool = True
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Loads GTSRB train, validation, and test datasets.
    If download fails (e.g. offline sandbox or server down), optionally falls back to SyntheticGTSRB.
    """
    train_transform, eval_transform = get_transforms(augment=True)

    try:
        # Load official Torchvision GTSRB
        full_train = datasets.GTSRB(
            root=str(data_dir),
            split="train",
            download=download,
            transform=train_transform
        )
        test_dataset = datasets.GTSRB(
            root=str(data_dir),
            split="test",
            download=download,
            transform=eval_transform
        )
        
        # Split full_train into train and validation
        total_len = len(full_train)
        val_len = int(total_len * val_ratio)
        train_len = total_len - val_len

        generator = torch.Generator().manual_seed(RANDOM_SEED)
        train_dataset, val_dataset = random_split(
            full_train, [train_len, val_len], generator=generator
        )

        return train_dataset, val_dataset, test_dataset

    except Exception as e:
        if use_synthetic_fallback:
            print(f"Notice: GTSRB download/load failed ({e}). Using synthetic dataset for local demonstration.")
            train_ds = SyntheticGTSRB(num_samples=1000, transform=train_transform)
            val_ds = SyntheticGTSRB(num_samples=200, transform=eval_transform)
            test_ds = SyntheticGTSRB(num_samples=300, transform=eval_transform)
            return train_ds, val_ds, test_ds
        else:
            raise e


def get_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Wraps datasets in PyTorch DataLoaders."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    return train_loader, val_loader, test_loader

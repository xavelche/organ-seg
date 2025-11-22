"""Data utilities for partially annotated organ segmentation."""

# Basic imports 
import json
import logging
import pathlib
import random
from typing import Any, Callable, List, Optional, Tuple

# External imports 
import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def collate_fn(batch: List[Any]) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Collate variable-length annotations."""
    imgs, masks, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), list(labels)

class ImageDataset(Dataset):
    """CT dataset with partial organ labels."""

    def __init__(self, data_root: str = "organseg/data", n_labeled: int = 800) -> None:
        root = pathlib.Path(data_root)
        img_dir = root / "train-images"
        label_csv = root / "train-labels.csv"
        classes_json = root / "annotated_labels.json"

        files = sorted(img_dir.glob("*.png"), key=lambda f: int(f.stem))
        self.image_files = files[:n_labeled]
        self.labels = pd.read_csv(label_csv, index_col=0).T
        self.num_classes = len(np.unique(self.labels.values))

        self.images = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in self.image_files]
        self.masks = [self.labels.iloc[i].values.reshape((256, 256)) for i in range(len(self.image_files))]

        with open(classes_json) as f:
            self.present_classes = json.load(f)[:n_labeled]

        logging.info(f"[ImageDataset] {len(self.images)} samples | {self.num_classes} classes")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        return self.images[idx], self.masks[idx], self.present_classes[idx]


class UnlabeledDataset(Dataset):
    """CT dataset without labels, but pre-applies weak & strong augmentations."""

    def __init__(self, data_root="organseg/data",
                 weak_tf=None,
                 strong_tf=None,
                 n_labeled=800,
                 n_unlabeled=1200):
        
        img_dir = pathlib.Path(data_root) / "train-images"
        files = sorted(img_dir.glob("*.png"), key=lambda f: int(f.stem))

        self.image_files = files[n_labeled:n_labeled+n_unlabeled]
        self.weak_tf = weak_tf
        self.strong_tf = strong_tf

        logging.info(f"[UnlabeledDataset] {len(self.image_files)} samples (with weak/strong augment)")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.image_files[idx]), cv2.IMREAD_GRAYSCALE)

        # Albumentations takes HWC
        img_np = np.array(img)

        # Weak augmentation
        if self.weak_tf:
            weak = self.weak_tf(image=img_np)["image"]
        else:
            weak = torch.tensor(img_np).unsqueeze(0).float()

        # Strong augmentation
        if self.strong_tf:
            strong = self.strong_tf(image=img_np)["image"]
        else:
            strong = torch.tensor(img_np).unsqueeze(0).float()

        return weak, strong
    
class TestDataset(Dataset):
    """Test images dataset."""

    def __init__(self, test_root: str = "organseg/data/test-images") -> None:
        root = pathlib.Path(test_root)
        self.image_files = sorted(root.glob("*.png"), key=lambda f: int(f.stem))
        self.transforms = A.Compose([
            A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
            ToTensorV2()
        ])
        logging.info(f"[TestDataset] {len(self.image_files)} samples")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img = cv2.imread(str(self.image_files[idx]), cv2.IMREAD_GRAYSCALE)
        return self.transforms(image=img)["image"], self.image_files[idx].stem

class AugmentedImageDataset(Dataset):
    """Apply albumentations transforms."""

    def __init__(self, dataset: Dataset, transforms: A.Compose) -> None:
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        img, mask, classes = self.dataset[idx]
        aug = self.transforms(image=np.array(img), mask=np.array(mask))
        return aug["image"], aug["mask"], classes

def get_dataloaders(data_root="organseg/data", batch_size=32, num_workers=2,
                    val_ratio=0.2, seed=42) -> Tuple[DataLoader, DataLoader, Tuple[int, ...], int]:
    """Train/val dataloaders."""
    random.seed(seed)
    torch.manual_seed(seed)

    base = ImageDataset(data_root)
    indices = list(range(len(base)))
    random.shuffle(indices)
    n_val = int(val_ratio * len(base))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    train_tf = A.Compose([
        A.HorizontalFlip(0.5), A.VerticalFlip(0.5),
        A.Affine(translate_percent={"x": (-0.125, 0.125), "y": (-0.125, 0.125)},
                 rotate=(-9, 9), scale=(0.8, 1.2), shear=(-10, 10),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        A.ElasticTransform(alpha=30, sigma=4, p=0.2),
        A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.5),
        ToTensorV2()
    ])
    val_tf = A.Compose([A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0), ToTensorV2()])

    train_ds = AugmentedImageDataset(torch.utils.data.Subset(base, train_idx), train_tf)
    val_ds = AugmentedImageDataset(torch.utils.data.Subset(base, val_idx), val_tf)

    cuda = torch.cuda.is_available()
    torch.backends.cudnn.benchmark = True

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=cuda,
                              persistent_workers=num_workers > 0,
                              prefetch_factor=2 if num_workers > 0 else None,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=cuda,
                            persistent_workers=num_workers > 0,
                            prefetch_factor=2 if num_workers > 0 else None,
                            collate_fn=collate_fn)

    input_shape = tuple(train_ds[0][0].shape)

    logging.info(
        f"[Split] Train: {len(train_idx)} samples | "
        f"Val: {len(val_idx)} samples | Seed: {seed}"
    )
    
    return train_loader, val_loader, input_shape, base.num_classes


def get_unlabeled_loader(data_root="organseg/data",
                          batch_size=32,
                          num_workers=4,
                          seed=42):
    
    random.seed(seed)
    torch.manual_seed(seed)


    weak_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
        ToTensorV2()])

    strong_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.3),
        A.Affine(translate_percent={"x": (-0.125, 0.125), "y": (-0.125, 0.125)},
                 rotate=(-9, 9), scale=(0.8, 1.2), shear=(-10, 10),
                 border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.ElasticTransform(alpha=40, sigma=5, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.GaussNoise(std_range=(0.1, 0.5), p=0.5),
        A.Blur(blur_limit=5, p=0.4),
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(0.1, 0.2), hole_width_range=(0.1, 0.2), p=0.3),
        A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
        ToTensorV2()
    ])

    dataset = UnlabeledDataset(
        data_root=data_root,
        weak_tf=weak_tf,
        strong_tf=strong_tf
    )

    cuda = torch.cuda.is_available()

    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=cuda,
                      persistent_workers=num_workers > 0,
                      prefetch_factor=2 if num_workers > 0 else None)

def visualize_samples(data_root="organseg/data", batch_size=9, seed=42, **kwargs):
    """Show a 3x3 grid of images with masks."""
    train_loader, _, _, _ = get_dataloaders(data_root, batch_size=max(1, batch_size), seed=seed, **kwargs)
    imgs, masks, labels = next(iter(train_loader))
    n = min(9, imgs.shape[0])

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for ax, i in zip(axes.flat, range(n)):
        ax.imshow(imgs[i].cpu().numpy().squeeze(), cmap="gray")
        ax.imshow(np.ma.masked_where(masks[i].cpu().numpy() == 0, masks[i].cpu().numpy()),
                  cmap="tab20", alpha=0.6)
        ax.set_title(f"{len(labels[i])} organs", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def visualize_unlabeled_augmented_samples(
    data_root="organseg/data",
    batch_size=4,
    seed=42,
    **kwargs
):
    """Show a 2x2 grid of unlabeled images: weak (left) and strong (right)."""

    unlabeled_loader = get_unlabeled_loader(
        data_root=data_root,
        batch_size=max(1, batch_size),
        seed=seed,
        **kwargs
    )

    weak_batch, strong_batch = next(iter(unlabeled_loader))

    weak_batch = weak_batch.cpu().numpy()
    strong_batch = strong_batch.cpu().numpy()

    n = min(4, weak_batch.shape[0])

    fig, axes = plt.subplots(2, 4, figsize=(8, 4)) 
    idx = 0
    for row in range(2):
        for col in range(0, 4, 2):
            if idx >= n:
                break

            weak_img = weak_batch[idx].squeeze()
            strong_img = strong_batch[idx].squeeze()

            # Weak
            axes[row, col].imshow(weak_img, cmap="gray")
            axes[row, col].set_title("Weak", fontsize=8)
            axes[row, col].axis("off")

            # Strong
            axes[row, col+1].imshow(strong_img, cmap="gray")
            axes[row, col+1].set_title("Strong", fontsize=8)
            axes[row, col+1].axis("off")

            idx += 1

    plt.tight_layout()
    plt.show()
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

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Local data folder (editable install). On Kaggle, pass data_root="/kaggle/input/organseg/data".
DEFAULT_DATA_ROOT = str(pathlib.Path(__file__).resolve().parent / "data")


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible numpy/random seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def collate_fn(batch: List[Any]) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Collate variable-length annotations."""
    imgs, masks, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), list(labels)

class ImageDataset(Dataset):
    """CT dataset with partial organ labels."""

    def __init__(self, data_root: str = DEFAULT_DATA_ROOT, n_labeled: int = 800) -> None:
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

        logging.info(f"[Dataset] Labeled: {len(self.images)} samples | Classes: {self.num_classes}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        return self.images[idx], self.masks[idx], self.present_classes[idx]


class UnlabeledDataset(Dataset):
    """CT dataset without labels, but pre-applies weak & strong augmentations."""

    def __init__(self, data_root=DEFAULT_DATA_ROOT,
                 weak_tf=None,
                 strong_tf=None,
                 n_labeled=800,
                 n_unlabeled=1200):
        
        img_dir = pathlib.Path(data_root) / "train-images"
        files = sorted(img_dir.glob("*.png"), key=lambda f: int(f.stem))

        self.image_files = files[n_labeled:n_labeled+n_unlabeled]
        self.weak_tf = weak_tf
        self.strong_tf = strong_tf

        logging.info(f"[Dataset] Unlabeled: {len(self.image_files)} samples (weak/strong augment)")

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

    def __init__(self, test_root: str = str(pathlib.Path(DEFAULT_DATA_ROOT) / "test-images")) -> None:
        root = pathlib.Path(test_root)
        self.image_files = sorted(root.glob("*.png"), key=lambda f: int(f.stem))
        self.transforms = A.Compose([
            A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
            ToTensorV2()
        ])
        logging.info(f"[Dataset] Test: {len(self.image_files)} samples")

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

def similarity_groups(images: List[np.ndarray], threshold: float = 0.95) -> np.ndarray:
    """Group near-duplicate slices (adjacent slices of one patient).

    Images are compared at 32x32 with a centered cosine similarity; pairs above
    `threshold` are linked and connected components form the groups. At 0.95 the
    800 labeled images give ~667 groups of at most ~11 slices.
    """
    x = np.stack([cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).ravel() for im in images]).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    adj = (x @ x.T) > threshold
    groups = -np.ones(len(images), dtype=int)
    for start in range(len(images)):
        if groups[start] >= 0:
            continue
        stack, groups[start] = [start], start
        while stack:
            for j in np.flatnonzero(adj[stack.pop()] & (groups < 0)):
                groups[j] = start
                stack.append(j)
    return groups


def make_folds(masks: List[np.ndarray], groups: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Group k-fold that spreads rare organs across folds.

    Groups are sorted by the rarity of the rarest organ they contain, then dealt
    to the currently smallest fold (ties broken at random). Returns a fold id per image.
    """
    rng = np.random.default_rng(seed)
    present = [set(np.unique(m)) - {0} for m in masks]
    freq = np.zeros(256)
    for p in present:
        for c in p:
            freq[c] += 1
    group_ids = np.unique(groups)
    rarity = {g: min((freq[c] for i in np.flatnonzero(groups == g) for c in present[i]), default=np.inf)
              for g in group_ids}
    order = sorted(group_ids, key=lambda g: (rarity[g], rng.random()))
    folds = np.zeros(len(masks), dtype=int)
    sizes = np.zeros(n_folds)
    for g in order:
        members = np.flatnonzero(groups == g)
        k = rng.choice(np.flatnonzero(sizes == sizes.min()))
        folds[members] = k
        sizes[k] += len(members)
    return folds


def build_train_transforms(aug: str = "v1") -> A.Compose:
    """Training augmentations.

    v1: the original recipe (horizontal + vertical flips).
    v2: no flips (left/right anatomy matters: flips cost ~0.035 Dice for other
        participants), stronger intensity jitter and random erasing of the image
        only, so the model learns to use context.
    """
    affine = A.Affine(translate_percent={"x": (-0.125, 0.125), "y": (-0.125, 0.125)},
                      rotate=(-9, 9), scale=(0.8, 1.2), shear=(-10, 10),
                      border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0)
    to_tensor = [A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0)]
    if aug == "v1":
        return A.Compose([A.HorizontalFlip(0.5), A.VerticalFlip(0.5), affine,
                          A.ElasticTransform(alpha=30, sigma=4, p=0.2), *to_tensor,
                          A.GaussNoise(std_range=(0.01, 0.05), p=0.5), ToTensorV2()])
    if aug == "v2":
        return A.Compose([affine,
                          A.ElasticTransform(alpha=30, sigma=4, p=0.2),
                          A.RandomBrightnessContrast(0.15, 0.15, p=0.5),
                          A.RandomGamma((80, 120), p=0.3),
                          A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(0.05, 0.2),
                                          hole_width_range=(0.05, 0.2), fill=0, p=0.5),
                          *to_tensor,
                          A.GaussNoise(std_range=(0.01, 0.05), p=0.3), ToTensorV2()])
    raise ValueError(f"Unknown aug '{aug}'. Use 'v1' or 'v2'.")


class PseudoLabeledDataset(Dataset):
    """Unlabeled train images with pseudo-labels saved by `organseg.predict pseudo`.

    The npz holds `indices` (train image ids) and `labels` (N, 256, 256) uint8
    where 255 marks ignored low-confidence pixels. Every organ counts as annotated.
    """

    def __init__(self, data_root: str, npz_path: str) -> None:
        d = np.load(npz_path)
        img_dir = pathlib.Path(data_root) / "train-images"
        self.images = [cv2.imread(str(img_dir / f"{i}.png"), cv2.IMREAD_GRAYSCALE) for i in d["indices"]]
        self.masks = list(d["labels"])
        self.annotated = list(range(1, 55))
        logging.info(f"[Dataset] Pseudo-labeled: {len(self.images)} samples from {npz_path}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], self.masks[idx], self.annotated


def rare_organ_weights(masks: List[np.ndarray], power: float = 0.5) -> np.ndarray:
    """Sampling weight per image: (median organ frequency / frequency of its rarest organ) ** power, at least 1."""
    present = [set(np.unique(m)) - {0, 255} for m in masks]
    freq = np.zeros(256)
    for p in present:
        for c in p:
            freq[c] += 1
    med = np.median(freq[freq > 0])
    w = [max(1.0, max((med / freq[c] for c in p), default=1.0)) ** power for p in present]
    return np.asarray(w)


def split_indices(base: "ImageDataset", n_folds=None, fold=0, seed=42,
                  val_ratio=0.2) -> Tuple[List[int], List[int]]:
    """(train, val) indices of the labeled images; see `get_dataloaders` for the modes."""
    if n_folds is None:
        rng = random.Random(seed)
        indices = list(range(len(base)))
        rng.shuffle(indices)
        n_val = int(val_ratio * len(base))
        return indices[n_val:], indices[:n_val]
    folds = make_folds(base.masks, similarity_groups(base.images), n_folds, seed)
    return np.flatnonzero(folds != fold).tolist(), np.flatnonzero(folds == fold).tolist()


def get_dataloaders(data_root=DEFAULT_DATA_ROOT, batch_size=32, num_workers=2,
                    val_ratio=0.2, seed=42, n_folds=None, fold=0, aug="v1",
                    pseudo_labels=None, oversample_rare=0.0,
                    ) -> Tuple[DataLoader, DataLoader, Tuple[int, ...], int]:
    """Train/val dataloaders.

    Split:
      - n_folds=None: the original random split (val_ratio, seed). Kept to compare
        with past runs, but adjacent slices of a patient leak across it.
      - n_folds=k: group k-fold (near-duplicate slices stay together, rare organs
        spread); `fold` is the validation fold. Use this for new experiments.
    pseudo_labels: npz path(s) added to the training set only.
    oversample_rare: power of the rare-organ sampling weights (0 = uniform).
    """
    random.seed(seed)
    torch.manual_seed(seed)

    base = ImageDataset(data_root)
    g = torch.Generator().manual_seed(seed)
    train_idx, val_idx = split_indices(base, n_folds, fold, seed, val_ratio)

    train_tf = build_train_transforms(aug)
    val_tf = A.Compose([A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0), ToTensorV2()])

    train_sets = [torch.utils.data.Subset(base, train_idx)]
    train_masks = [base.masks[i] for i in train_idx]
    for path in ([pseudo_labels] if isinstance(pseudo_labels, str) else pseudo_labels or []):
        pl = PseudoLabeledDataset(data_root, path)
        train_sets.append(pl)
        train_masks += pl.masks
    train_ds = AugmentedImageDataset(torch.utils.data.ConcatDataset(train_sets), train_tf)
    val_ds = AugmentedImageDataset(torch.utils.data.Subset(base, val_idx), val_tf)

    sampler = None
    if oversample_rare > 0:
        w = torch.as_tensor(rare_organ_weights(train_masks, oversample_rare), dtype=torch.double)
        sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=g)

    cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=num_workers, pin_memory=cuda,
                              persistent_workers=num_workers > 0,
                              prefetch_factor=2 if num_workers > 0 else None,
                              collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=cuda,
                            persistent_workers=num_workers > 0,
                            prefetch_factor=2 if num_workers > 0 else None,
                            collate_fn=collate_fn)

    input_shape = tuple(train_ds[0][0].shape)
    split = "random" if n_folds is None else f"fold {fold}/{n_folds}"
    logging.info(f"[Split] {split} | Train: {len(train_ds)} | Val: {len(val_idx)} | Seed: {seed} | Aug: {aug}")

    return train_loader, val_loader, input_shape, base.num_classes


def get_unlabeled_dataloaders(data_root=DEFAULT_DATA_ROOT,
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
                      prefetch_factor=2 if num_workers > 0 else None,
                      worker_init_fn=seed_worker)

def visualize_samples(data_root=DEFAULT_DATA_ROOT, batch_size=9, seed=42, **kwargs):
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
    data_root=DEFAULT_DATA_ROOT,
    batch_size=4,
    seed=42,
    **kwargs
):
    """Show a 2x2 grid of unlabeled images: weak (left) and strong (right)."""

    unlabeled_loader = get_unlabeled_dataloaders(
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
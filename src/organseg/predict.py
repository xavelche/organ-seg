"""Ensemble inference: submission CSV, validation of an ensemble, pseudo-labels.

    python -m organseg.predict submit --models ckpt/a ckpt/b --out submission.csv
    python -m organseg.predict pseudo --models ckpt/a_fold0 --out pl_fold0.npz --conf 0.9
    python -m organseg.predict evaluate --models ckpt/a_fold0 ckpt/b_fold0 --n-folds 5 --fold 0

Ensembling averages softmax probabilities (optionally weighted) of models that
can differ in architecture and input size.
"""

# Basic imports
import argparse
import logging
import pathlib
from typing import List, Optional, Sequence

# External imports
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm.auto import tqdm

# Internal imports
from .data import DEFAULT_DATA_ROOT, ImageDataset, split_indices
from .loss import IGNORE_INDEX
from .metrics import DiceAccumulator
from .models import load_model
from .utils import get_device, save_csv

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _load_images(paths: Sequence[pathlib.Path]) -> np.ndarray:
    return np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths])


@torch.no_grad()
def predict_proba(models: List[torch.nn.Module], images: np.ndarray, device: str,
                  weights: Optional[Sequence[float]] = None, tta: str = "none",
                  batch_size: int = 16) -> np.ndarray:
    """Weighted mean of softmax probabilities, (N, C, H, W) float16.

    tta: "none" or "hflip". Flips hurt as training augmentation for other
    participants, so only use "hflip" if it wins on validation.
    """
    weights = np.asarray(weights if weights is not None else [1.0] * len(models), dtype=np.float32)
    weights = weights / weights.sum()
    out = None
    for start in tqdm(range(0, len(images), batch_size), desc="Predicting"):
        x = torch.from_numpy(images[start:start + batch_size]).float().div(255).unsqueeze(1).to(device)
        p = 0
        for w, m in zip(weights, models):
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                probs = F.softmax(m(x).float(), dim=1)
                if tta == "hflip":
                    probs = 0.5 * (probs + F.softmax(m(x.flip(-1)).float(), dim=1).flip(-1))
            p = p + w * probs
        p = p.cpu().numpy().astype(np.float16)
        if out is None:
            out = np.empty((len(images), *p.shape[1:]), dtype=np.float16)
        out[start:start + len(p)] = p
    return out


def probs_to_labels(probs: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Argmax, pixels below the confidence threshold set to background."""
    labels = probs.argmax(1).astype(np.uint8)
    if threshold > 0:
        labels[probs.max(1) < threshold] = 0
    return labels


def remove_small_components(labels: np.ndarray, min_size: int = 0) -> np.ndarray:
    """Drop connected components smaller than `min_size` pixels, per organ (set to background)."""
    if min_size <= 0:
        return labels
    out = labels.copy()
    for img in out:
        for c in np.unique(img):
            if c == 0:
                continue
            comp, n = ndimage.label(img == c)
            if n == 0:
                continue
            sizes = ndimage.sum(np.ones_like(comp), comp, index=np.arange(1, n + 1))
            for k in np.flatnonzero(sizes < min_size) + 1:
                img[comp == k] = 0
    return out


def make_submission(model_dirs: List[str], out_csv: str = "submission.csv",
                    test_root: Optional[str] = None, weights=None, threshold: float = 0.0,
                    tta: str = "none", min_size: int = 0) -> np.ndarray:
    device = get_device()
    test_root = pathlib.Path(test_root or pathlib.Path(DEFAULT_DATA_ROOT) / "test-images")
    files = sorted(test_root.glob("*.png"), key=lambda f: int(f.stem))
    models = [load_model(d, device) for d in model_dirs]
    probs = predict_proba(models, _load_images(files), device, weights, tta)
    labels = remove_small_components(probs_to_labels(probs, threshold), min_size)
    save_csv({f.stem: lab for f, lab in zip(files, labels)}, out_csv)
    return labels


def make_pseudo_labels(model_dirs: List[str], out_npz: str, data_root: Optional[str] = None,
                       conf: float = 0.9, weights=None, tta: str = "none",
                       indices: Optional[Sequence[int]] = None) -> None:
    """Pseudo-label the 1200 unlabeled train images (800..1999).

    Pixels whose ensemble confidence is below `conf` are set to IGNORE_INDEX.
    To avoid leakage in k-fold, pseudo-labels used for fold k must come from
    models trained without fold k's validation images (e.g. the fold-k model).
    """
    device = get_device()
    img_dir = pathlib.Path(data_root or DEFAULT_DATA_ROOT) / "train-images"
    indices = list(range(800, 2000)) if indices is None else list(indices)
    models = [load_model(d, device) for d in model_dirs]
    probs = predict_proba(models, _load_images([img_dir / f"{i}.png" for i in indices]), device, weights, tta)
    labels = probs.argmax(1).astype(np.uint8)
    labels[probs.max(1) < conf] = IGNORE_INDEX
    np.savez_compressed(out_npz, indices=np.asarray(indices), labels=labels)
    kept = (labels != IGNORE_INDEX).mean()
    logging.info(f"[Pseudo] {len(indices)} images -> {out_npz} | confident pixels: {kept:.1%}")


def evaluate_ensemble(model_dirs: List[str], data_root: Optional[str] = None, n_folds=None, fold: int = 0,
                      seed: int = 42, weights=None, tta: str = "none",
                      thresholds=(0.0, 0.25, 0.5, 0.8), min_sizes=(0, 20, 50)) -> dict:
    """Challenge Dice of an ensemble on one validation split, for a grid of
    confidence thresholds and small-component sizes. All models must have been
    trained with that split held out."""
    device = get_device()
    base = ImageDataset(data_root or DEFAULT_DATA_ROOT)
    _, val_idx = split_indices(base, n_folds, fold, seed)
    images = np.stack([base.images[i] for i in val_idx])
    targets = np.stack([base.masks[i] for i in val_idx])
    annotated = [base.present_classes[i] for i in val_idx]
    models = [load_model(d, device) for d in model_dirs]
    probs = predict_proba(models, images, device, weights, tta)

    grid = {}
    for t in thresholds:
        labels = probs_to_labels(probs, t)
        for m in min_sizes:
            acc = DiceAccumulator()
            acc.update_labels(remove_small_components(labels, m), targets, annotated)
            grid[(t, m)] = acc.compute()["dice"]
            logging.info(f"[Eval] threshold={t} min_size={m} -> Dice {grid[(t, m)]:.4f}")
    best = max(grid, key=grid.get)
    logging.info(f"[Eval] best: threshold={best[0]} min_size={best[1]} Dice {grid[best]:.4f}")
    return grid


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("submit", "pseudo"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", required=True, help="checkpoint folders")
        p.add_argument("--weights", nargs="+", type=float)
        p.add_argument("--out", required=True)
        p.add_argument("--tta", default="none", choices=["none", "hflip"])
        p.add_argument("--data-root", default=None)
    sub.choices["submit"].add_argument("--threshold", type=float, default=0.0)
    sub.choices["submit"].add_argument("--min-size", type=int, default=0)
    sub.choices["pseudo"].add_argument("--conf", type=float, default=0.9)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--models", nargs="+", required=True)
    ev.add_argument("--weights", nargs="+", type=float)
    ev.add_argument("--tta", default="none", choices=["none", "hflip"])
    ev.add_argument("--data-root", default=None)
    ev.add_argument("--n-folds", type=int, default=None)
    ev.add_argument("--fold", type=int, default=0)
    a = parser.parse_args(argv)

    if a.cmd == "submit":
        test_root = pathlib.Path(a.data_root) / "test-images" if a.data_root else None
        make_submission(a.models, a.out, test_root, a.weights, a.threshold, a.tta, a.min_size)
    elif a.cmd == "evaluate":
        evaluate_ensemble(a.models, a.data_root, a.n_folds, a.fold, weights=a.weights, tta=a.tta)
    else:
        make_pseudo_labels(a.models, a.out, a.data_root, a.conf, a.weights, a.tta)


if __name__ == "__main__":
    main()

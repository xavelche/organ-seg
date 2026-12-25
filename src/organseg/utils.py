"""Utils for model evaluation and submission."""

# Basic imports 
import logging
import os
import random
from pathlib import Path
from typing import Dict, Literal

# External imports 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

# Internal imports 
from .metrics import DiceAccumulator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def seed_everything(seed: int = 42) -> None:
    """Seed python, numpy and torch (CPU and all GPUs)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    """CUDA (Kaggle) if available, else Apple MPS, else CPU.

    Override with ORGANSEG_DEVICE=cpu (e.g. ConvNeXt backward fails on MPS).
    """
    if os.environ.get("ORGANSEG_DEVICE"):
        return os.environ["ORGANSEG_DEVICE"]
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def plot_pred(idx: int, x: torch.Tensor, y: torch.Tensor, labels: list, 
              logits: torch.Tensor, thresh: float = 0.0) -> None:
    """Show ground truth vs prediction side-by-side."""
    probs = F.softmax(logits, dim=1)
    max_probs, pred = probs.max(dim=1)
    
    if thresh > 0:
        pred = pred.clone()
        pred[(max_probs < thresh) & (pred != 0)] = 0
    
    img = x[idx].squeeze().cpu().numpy()
    pred_mask = np.ma.masked_where(pred[idx].cpu().numpy() == 0, pred[idx].cpu().numpy())
    gt_mask = np.ma.masked_where(y[idx].cpu().numpy() == 0, y[idx].cpu().numpy())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    ax1.imshow(img, cmap="gray")
    ax1.imshow(gt_mask, cmap="tab20", alpha=0.6)
    ax1.set_title(f"GT ({len(labels[idx])} organs)")
    ax1.axis("off")
    
    ax2.imshow(img, cmap="gray")
    ax2.imshow(pred_mask, cmap="tab20", alpha=0.6)
    ax2.set_title("Prediction")
    ax2.axis("off")
    
    plt.tight_layout()
    plt.show()


def eval_model(model, loader, thresh: float = 0.8, tta: str = "none") -> Dict[str, float]:
    """Challenge Dice on a whole loader, with optional test-time augmentation.

    Returns the score on annotated organs only (the fair validation number) and
    on all organs (penalizes predictions of unannotated organs).
    """
    device = next(model.parameters()).device
    ann = DiceAccumulator(confidence_threshold=thresh)
    full = DiceAccumulator(confidence_threshold=thresh)

    with torch.no_grad():
        for x, y, labels in tqdm(loader, desc="Evaluating"):
            logits = predict(model, x.to(device), tta)
            ann.update(logits, y, labels)
            full.update(logits, y)

    return {"dice_annotated": ann.compute()["dice"], "dice_all": full.compute()["dice"]}


def predict(model: torch.nn.Module, x: torch.Tensor, 
            tta: Literal["none", "hflip", "multi"] = "none") -> torch.Tensor:
    """Inference with optional test-time augmentation.
    
    Args:
        model: Segmentation model
        x: Input images (B, C, H, W)
        tta: Augmentation mode
            - "none": No TTA
            - "hflip": Horizontal flip
            - "multi": 4-way (H, V, HV flips)
    
    Returns:
        Logits (B, C, H, W)
    """
    model.eval()
    
    def fwd(inp):
        with torch.inference_mode():
            out = model(inp)
            return out[0] if isinstance(out, tuple) else out
    
    base = fwd(x)
    
    if tta == "none":
        return base
    
    if tta == "hflip":
        x_h = torch.flip(x, dims=[-1])
        return 0.5 * (base + torch.flip(fwd(x_h), dims=[-1]))
    
    if tta == "multi":
        preds = [base]
        
        # H flip
        x_h = torch.flip(x, dims=[-1])
        preds.append(torch.flip(fwd(x_h), dims=[-1]))
        
        # V flip
        x_v = torch.flip(x, dims=[-2])
        preds.append(torch.flip(fwd(x_v), dims=[-2]))
        
        # HV flip
        x_hv = torch.flip(x, dims=[-1, -2])
        preds.append(torch.flip(fwd(x_hv), dims=[-1, -2]))
        
        return torch.stack(preds).mean(dim=0)
    
    raise ValueError(f"Invalid tta mode: {tta}")


def save_csv(preds: Dict[str, np.ndarray], path: str = "submission.csv",
             shape: tuple = (256, 256)) -> None:
    """Save predictions as CSV for submission.
    
    Args:
        preds: {image_name: mask (H, W)}
        path: Output CSV path
        shape: Expected image size
    """
    logging.info(f"Generating CSV: {path}")
    
    names = sorted(preds.keys(), key=int)
    data = {}
    
    for name in tqdm(names, desc="Processing"):
        mask = preds[name]
        assert mask.shape == shape, f"Shape mismatch for {name}: {mask.shape}"
        data[f"{name}.png"] = mask.flatten()
    
    df = pd.DataFrame(data)
    df.index = [f"Pixel {i}" for i in range(shape[0] * shape[1])]
    df.index.name = ""
    df.to_csv(path)
    
    logging.info(f"Saved {len(names)} predictions")


def save_png(preds: Dict[str, np.ndarray], out_dir: str = "preds",
             n_classes: int = 54) -> None:
    """Save predictions as PNG images for visualization.
    
    Args:
        preds: {image_name: mask (H, W)}
        out_dir: Output directory
        n_classes: Number of classes for colormap
    """
    Path(out_dir).mkdir(exist_ok=True)
    logging.info(f"Saving PNGs to {out_dir}/")
    
    for name, mask in tqdm(preds.items(), desc="Saving"):
        plt.figure(figsize=(3, 3), dpi=100)
        plt.imshow(mask, cmap="tab20", vmin=0, vmax=n_classes)
        plt.axis("off")
        plt.savefig(f"{out_dir}/{name}.png", bbox_inches="tight", pad_inches=0)
        plt.close()
    
    logging.info(f"Saved {len(preds)} images")
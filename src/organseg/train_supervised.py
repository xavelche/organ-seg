"""Supervised training for partially annotated multi-organ segmentation.

Features:
- Any model from `models.build_model` (smp CNNs, DINOv3 ConvNeXt U-Net, DINO ViT + DPT)
- Marginal loss for partial labels (`loss_name="marginal"`) or the legacy combined loss
- Group k-fold validation with the official challenge Dice
- Lower LR on the pre-trained encoder, optional EMA of the weights
- Mixed precision (AMP) on CUDA, plain fp32 on MPS/CPU for local smoke tests
- Gradient accumulation, linear warmup + cosine annealing, early stopping
- Checkpoint = weights + full config + validation metrics (`models.save_model`)
"""

# Basic imports
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional

# External imports
import numpy as np
import torch
import torch.nn.utils as nn_utils
import torch.optim as optim
from timm.utils import ModelEmaV3
from tqdm.auto import tqdm

# Internal imports
from .data import DEFAULT_DATA_ROOT, get_dataloaders
from .loss import build_loss
from .metrics import DiceAccumulator, NUM_ORGANS
from .models import build_model, load_model, param_groups, save_model
from .utils import get_device, seed_everything

logging.basicConfig(level=logging.INFO, format="%(message)s")

DEFAULTS: Dict[str, Any] = dict(
    # Data
    data_root=DEFAULT_DATA_ROOT,
    n_folds=None,           # None: legacy random split; 5: group k-fold (recommended)
    fold=0,
    val_ratio=0.2,
    aug="v1",               # "v1" (flips) or "v2" (no flips, erasing)
    pseudo_labels=None,     # npz path(s) from `python -m organseg.predict pseudo`
    oversample_rare=0.0,    # rare-organ sampling power, 0 = uniform
    batch_size=4,
    accum_steps=16,
    num_workers=4,
    # Model
    model_name="deeplabv3plus",
    encoder_name="efficientnet-b4",
    encoder_weights="imagenet",
    input_norm="none",      # "imagenet" for new runs; "none" reproduces old checkpoints
    decoder_channels=[256, 128, 64, 32, 16],
    backbone="vit_small_patch16_dinov3.lvd1689m",  # dino_dpt only
    img_size=512,           # dino_dpt only, multiple of the patch size
    dpt_features=256,       # dino_dpt only
    drop_path_rate=0.1,     # dino_dpt only
    grad_checkpointing=False,  # dino_dpt only: less memory, ~30% slower
    # Optimization
    lr_max=1e-4,
    lr_min=1e-6,
    encoder_lr_mult=1.0,    # e.g. 0.1 for DINO backbones
    weight_decay=1e-4,
    grad_clip=1.0,
    num_epochs=250,
    warmup_epochs=25,
    patience=20,
    ema_decay=0.0,          # e.g. 0.999; validation and checkpoint then use the EMA weights
    seed=42,
    # Loss
    loss_name="combined",   # "combined" (legacy) or "marginal"
    ce_weight=1.0,
    dice_weight=1.0,
    exclusion_weight=0.0,
    focal_weight=0.0,
    focal_gamma=2.0,
    tversky_alpha=0.5,
    tversky_beta=0.5,
    # Evaluation
    confidence_threshold=0.8,
    eval_thresholds=[0.0, 0.25, 0.5, 0.8],
    # Output
    checkpoint_dir="./checkpoints",
    run_name=None,          # default: <model_name>_fold<fold>
    limit_batches=None,     # e.g. 2 for a quick local smoke test
)


def get_lr_schedule(epoch: int, config: Dict[str, Any]) -> float:
    """Linear warmup + cosine annealing."""
    if epoch < config["warmup_epochs"]:
        return config["lr_min"] + (config["lr_max"] - config["lr_min"]) * epoch / config["warmup_epochs"]
    progress = (epoch - config["warmup_epochs"]) / max(1, config["num_epochs"] - config["warmup_epochs"])
    return config["lr_min"] + 0.5 * (config["lr_max"] - config["lr_min"]) * (1 + math.cos(progress * math.pi))


def train_epoch(model, loader, optimizer, loss_fn, metric_fn, scaler, device, config,
                ema: Optional[ModelEmaV3] = None) -> Dict[str, float]:
    """Train one epoch with AMP and gradient accumulation. `metric_fn` is unused (kept for API)."""
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad()
    use_amp = device == "cuda"

    def step_optimizer():
        scaler.unscale_(optimizer)
        nn_utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        if ema is not None:
            ema.update(model)

    for step, (images, masks, present_classes) in enumerate(tqdm(loader, desc="Training", leave=False)):
        if config.get("limit_batches") and step >= config["limit_batches"]:
            break
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)

        with torch.autocast(device_type=device, enabled=use_amp):
            logits = model(images)
        loss = loss_fn(logits.float(), masks, present_classes) / config["accum_steps"]

        if not torch.isfinite(loss):
            logging.warning(f"Non-finite loss at step {step}, skipping batch")
            continue

        scaler.scale(loss).backward()
        n += 1
        total_loss += loss.item() * config["accum_steps"]

        if n % config["accum_steps"] == 0:
            step_optimizer()

    if n % config["accum_steps"] != 0:
        step_optimizer()

    return {"loss": total_loss / max(n, 1)}


@torch.no_grad()
def collect_logits_metrics(model, loader, loss_fn, device, thresholds, limit_batches=None):
    """One pass over the loader: loss and one DiceAccumulator per threshold."""
    model.eval()
    total_loss, n = 0.0, 0
    accs = {t: DiceAccumulator(confidence_threshold=t) for t in thresholds}
    for step, (images, masks, present_classes) in enumerate(tqdm(loader, desc="Validation", leave=False)):
        if limit_batches and step >= limit_batches:
            break
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(images)
        logits = logits.float()
        total_loss += loss_fn(logits, masks, present_classes).item()
        for acc in accs.values():
            acc.update(logits, masks, present_classes)
        n += 1
    return total_loss / max(n, 1), accs


def validate_epoch(model, loader, loss_fn, device, confidence_threshold: float = 0.0,
                   limit_batches=None) -> Dict[str, Any]:
    """Validate with the challenge metric, aggregated over the whole set."""
    loss, accs = collect_logits_metrics(model, loader, loss_fn, device, [confidence_threshold], limit_batches)
    acc = accs[confidence_threshold]
    return {"loss": loss, **acc.compute(), "per_class": acc.per_class().tolist()}


def train(config: Dict[str, Any]) -> Dict[str, Any]:
    """Main supervised training loop. Returns the best validation metrics."""
    config = {**DEFAULTS, **config}
    seed_everything(config["seed"])
    device = get_device()

    run_name = config["run_name"] or f"{config['model_name']}_fold{config['fold']}"
    out_dir = Path(config["checkpoint_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("=" * 60)
    logging.info(f"SUPERVISED TRAINING | {run_name} | device={device}")
    logging.info(json.dumps({k: v for k, v in config.items() if k != "data_root"}, default=str))
    logging.info("=" * 60)

    train_loader, val_loader, _, num_classes = get_dataloaders(
        data_root=config["data_root"], batch_size=config["batch_size"],
        num_workers=config["num_workers"], seed=config["seed"], val_ratio=config["val_ratio"],
        n_folds=config["n_folds"], fold=config["fold"], aug=config["aug"],
        pseudo_labels=config["pseudo_labels"], oversample_rare=config["oversample_rare"],
    )

    model = build_model(config, num_classes=num_classes).to(device)
    optimizer = optim.AdamW(param_groups(model, config["lr_max"], config["encoder_lr_mult"]),
                            lr=config["lr_max"], weight_decay=config["weight_decay"])
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: get_lr_schedule(epoch, config) / config["lr_max"])
    loss_fn = build_loss(config)
    scaler = torch.amp.GradScaler(device=device, enabled=device == "cuda")
    ema = ModelEmaV3(model, decay=config["ema_decay"]) if config["ema_decay"] > 0 else None

    best, best_dice, epochs_no_improve = {}, -1.0, 0
    history = []

    for epoch in range(config["num_epochs"]):
        lr = optimizer.param_groups[-1]["lr"]
        logging.info(f"\n[Epoch {epoch + 1}/{config['num_epochs']}] LR: {lr:.2e}")

        train_metrics = train_epoch(model, train_loader, optimizer, loss_fn, None, scaler, device, config, ema)
        eval_model_ = ema.module if ema is not None else model
        val = validate_epoch(eval_model_, val_loader, loss_fn, device,
                             config["confidence_threshold"], config["limit_batches"])
        scheduler.step()

        logging.info(f"[Train] Loss: {train_metrics['loss']:.4f}")
        logging.info(f"[Val]   Loss: {val['loss']:.4f} | Dice: {val['dice']:.4f} "
                     f"| Dice per image: {val['dice_per_image']:.4f}")
        history.append({"epoch": epoch + 1, "lr": lr, "train_loss": train_metrics["loss"],
                        **{k: val[k] for k in ("loss", "dice", "dice_per_image")}})

        dice = val["dice"] if np.isfinite(val["dice"]) else 0.0
        if dice > best_dice:
            logging.info(f"[Saved] Best model (Dice: {dice:.4f}, +{dice - max(best_dice, 0):.4f})")
            best_dice, epochs_no_improve = dice, 0
            best = {"epoch": epoch + 1, **val}
            save_model(eval_model_, {**config, "run_name": run_name}, out_dir, extra=best)
        elif epoch >= config["warmup_epochs"]:
            epochs_no_improve += 1
            if epochs_no_improve >= config["patience"]:
                logging.info(f"\n[Early stopping] After {epoch + 1} epochs")
                break

    # Threshold sweep on the best checkpoint (informative: picked on val, so optimistic)
    best_model = load_model(out_dir, device)
    _, accs = collect_logits_metrics(best_model, val_loader, loss_fn, device,
                                     config["eval_thresholds"], config["limit_batches"])
    best["thresholds"] = {str(t): a.compute()["dice"] for t, a in accs.items()}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({**best, "history": history}, f, indent=2, default=float)

    worst = np.argsort(np.nan_to_num(np.asarray(best.get("per_class", [np.nan] * NUM_ORGANS)), nan=1.0))[:5] + 1
    logging.info("=" * 60)
    logging.info(f"[Done] Best Dice: {best_dice:.4f} (epoch {best.get('epoch')}) | thresholds: "
                 + ", ".join(f"{t}: {d:.4f}" for t, d in best["thresholds"].items()))
    logging.info(f"[Done] Weakest organs: {worst.tolist()} | checkpoint: {out_dir}")
    logging.info("=" * 60)
    return best


def train_cv(config: Dict[str, Any], folds=None) -> Dict[str, Any]:
    """Train every fold of a group k-fold and report the mean validation Dice."""
    config = {**config, "n_folds": config.get("n_folds") or 5}
    folds = range(config["n_folds"]) if folds is None else folds
    base = config.get("run_name") or config["model_name"]
    scores = {}
    for k in folds:
        res = train({**config, "fold": k, "run_name": f"{base}_fold{k}"})
        scores[k] = res["dice"]
    mean = float(np.mean(list(scores.values())))
    logging.info(f"[CV] {base}: per fold {scores} | mean {mean:.4f}")
    return {"per_fold": scores, "mean": mean}

"""Supervised training for partially annotated multi-organ segmentation.

Features:
- Mixed precision (AMP)
- Gradient accumulation
- Linear warmup + cosine annealing LR
- Early stopping
- Checkpointing with save_pretrained
"""

# Basic imports 
import logging
from pathlib import Path
from typing import Dict, Any

# External imports 
import torch
import torch.nn.utils as nn_utils
import torch.optim as optim
from tqdm.auto import tqdm
import segmentation_models_pytorch as smp

# Internal imports 
from .data import get_dataloaders
from .loss import SegCombinedLoss
from .metrics import dice_annotated_only

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def get_lr_schedule(epoch: int, config: Dict[str, Any]) -> float:
    """Linear warmup + cosine annealing."""
    if epoch < config["warmup_epochs"]:
        return config["lr_min"] + (config["lr_max"] - config["lr_min"]) * epoch / config["warmup_epochs"]
    progress = (epoch - config["warmup_epochs"]) / (config["num_epochs"] - config["warmup_epochs"])
    return config["lr_min"] + 0.5 * (config["lr_max"] - config["lr_min"]) * (1 + torch.cos(torch.tensor(progress * 3.1415926)))


def train_epoch(model, loader, optimizer, loss_fn, metric_fn, scaler, device, config) -> Dict[str, float]:
    """Train one epoch with AMP and gradient accumulation."""
    model.train()
    total_loss, total_dice = 0.0, 0.0
    optimizer.zero_grad()

    for step, (images, masks, present_classes) in enumerate(tqdm(loader, desc="Training")):
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)

        with torch.amp.autocast(device_type="cuda"):
            outputs = model(images)
            logits = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
            loss = loss_fn(logits, masks, present_classes) / config["accum_steps"]

        if not torch.isfinite(loss):
            logging.warning(f"Non-finite loss at step {step}: {loss.item()}")
            optimizer.zero_grad()
            continue

        scaler.scale(loss).backward()

        if (step + 1) % config["accum_steps"] == 0:
            scaler.unscale_(optimizer)
            nn_utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        with torch.no_grad():
            dice = metric_fn(logits, masks, present_classes)

        total_loss += loss.item() * config["accum_steps"]
        total_dice += dice.item()

    # Handle remaining gradients
    if len(loader) % config["accum_steps"] != 0:
        scaler.unscale_(optimizer)
        nn_utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    n = len(loader)
    return {"loss": total_loss / n, "dice": total_dice / n}


def validate_epoch(model, loader, loss_fn, metric_fn, device) -> Dict[str, float]:
    """Validate one epoch."""
    model.eval()
    total_loss, total_dice = 0.0, 0.0

    with torch.no_grad():
        for images, masks, present_classes in tqdm(loader, desc="Validation"):
            images = images.to(device)
            masks = masks.to(device, dtype=torch.long)

            outputs = model(images)
            logits = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
            loss = loss_fn(logits, masks, present_classes)
            dice = metric_fn(logits, masks, present_classes)

            total_loss += loss.item()
            total_dice += dice.item()

    n = len(loader)
    return {"loss": total_loss / n, "dice": total_dice / n}


def train(config: Dict[str, Any]) -> None:
    """Main supervised training loop."""
    # Defaults
    defaults = dict(
    # Data
    data_root="/kaggle/working/organ_segmentation/organseg/data",
    batch_size=4,
    accum_steps=16,
    num_workers=4,

    # Optimization
    lr_max=1e-3,
    lr_min=1e-6,
    weight_decay=1e-4,
    grad_clip=1.0,

    # Training schedule
    num_epochs=250,
    warmup_epochs=10,
    patience=50,

    # Checkpoints
    checkpoint_dir="../models",

    # Model
    encoder_name="efficientnet-b4",
    encoder_weights="imagenet",
    seed=42,
    pooling="max",
    dropout=0.5,

    # Loss hyperparameters
    ce_weight=1.0,
    dice_weight=1.0,
    focal_weight=0.0,
    focal_gamma=2.0,

    # Tversky
    tversky_alpha=0.3,
    tversky_beta=0.7,

    # Additional
    confidence_threshold=0.8
)
    config = {**defaults, **config}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for AMP training.")

    device = "cuda"
    torch.backends.cudnn.benchmark = True

    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"[Device] {device}")
    logging.info(f"[Data] root={config['data_root']} | batch={config['batch_size']} | accum_steps={config['accum_steps']}")
    logging.info(f"[Model] DeepLabV3+ | encoder={config['encoder_name']} | pretrained={config['encoder_weights']}")
    logging.info(f"[Optimizer] AdamW | lr_max={config['lr_max']} | lr_min={config['lr_min']}")
    logging.info(f"[Regularization] weight_decay={config['weight_decay']} | dropout={config['dropout']}")
    logging.info(f"[Checkpoint] dir={checkpoint_dir}")

    # Load data
    train_loader, val_loader, _, num_classes = get_dataloaders(
        data_root=config["data_root"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        seed=config["seed"]
    )

    # Model
    model = smp.DeepLabV3Plus(
        encoder_name=config["encoder_name"],
        encoder_weights=config["encoder_weights"],
        in_channels=1,
        classes=num_classes,
        aux_params=dict(pooling=config["pooling"], dropout=config["dropout"], activation=None, classes=num_classes)
    ).to(device)

    # Optimizer & scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config["lr_max"], weight_decay=config["weight_decay"])
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: get_lr_schedule(epoch, config) / config["lr_max"])

    # Loss & metrics
    loss_fn = SegCombinedLoss(
        ce_weight=config["ce_weight"],
        dice_weight=config["dice_weight"],
        focal_weight=config["focal_weight"],
        focal_gamma=config["focal_gamma"],
        tversky_alpha=config["tversky_alpha"],
        tversky_beta=config["tversky_beta"],
    )
    metric_fn = dice_annotated_only(confidence_threshold=config["confidence_threshold"])

    logging.info(
    "[Loss] SegCombinedLoss "
    f"[CE={config['ce_weight']}] "
    f"[Dice={config['dice_weight']}] "
    f"[Focal={config['focal_weight']}, γ={config['focal_gamma']}] "
    f"[Tversky α={config['tversky_alpha']}, β={config['tversky_beta']}]"
)
    logging.info(f"[Metric] Dice (annotated only, thr={config['confidence_threshold']})")

    # AMP scaler
    scaler = torch.amp.GradScaler(device="cuda")
    best_dice = 0.0
    epochs_no_improve = 0

    for epoch in range(config["num_epochs"]):
        logging.info(f"\n[Epoch {epoch+1}/{config['num_epochs']}] LR={optimizer.param_groups[0]['lr']:.2e}")

        train_metrics = train_epoch(model, train_loader, optimizer, loss_fn, metric_fn, scaler, device, config)
        val_metrics = validate_epoch(model, val_loader, loss_fn, metric_fn, device)

        scheduler.step()

        logging.info(f"[Train] loss={train_metrics['loss']:.4f} | dice={train_metrics['dice']:.4f}")
        logging.info(f"[Val]   loss={val_metrics['loss']:.4f} | dice={val_metrics['dice']:.4f}")    

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            epochs_no_improve = 0
            model.save_pretrained(checkpoint_dir / "best_model")
            logging.info(f"[Checkpoint] new best model saved (dice={best_dice:.4f})")
        else:
            epochs_no_improve += 1
            logging.info(f"[EarlyStopping] No improvement since {epochs_no_improve} epochs")
            if epochs_no_improve >= config["patience"]:
                logging.info(f"[Skip] No improvement since {epochs_no_improve} epochs")
                break

    logging.info(f"[Done] best validation dice={best_dice:.4f}")
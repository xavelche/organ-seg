"""Semi-supervised training with Dense FixMatch.

Implementation based on:
    Dense FixMatch (Martí et al., 2022): https://arxiv.org/abs/2210.09919
    
Method:
- Pseudo-labels from weakly-augmented view (teacher model via Mean Teacher)
- Consistency loss on strongly-augmented view (student model)
- Spatial matching operation for dense predictions
- Only high-confidence pseudo-labels used (threshold τ)
"""

# Basic imports
import logging
from pathlib import Path
from typing import Dict, Any

# External imports
import torch
import torch.nn.utils as nn_utils
import torch.optim as optim
import torch.nn.functional as F
from tqdm.auto import tqdm
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

# Internal imports
from .data import get_dataloaders, get_unlabeled_loader
from .loss import SegCombinedLoss
from .metrics import dice_annotated_only

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Augmentation pipelines (α = weak, A = strong)

def get_weak_augment():
    """Weak augmentation α: random crop + flip."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
        ToTensorV2()
    ])


def get_strong_augment():
    """Strong augmentation A: crop + flip + color + geometric (RandAugment-style)."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        # Geometric transforms
        A.Affine(
            translate_percent={"x": (-0.125, 0.125), "y": (-0.125, 0.125)},
            rotate=(-15, 15),
            scale=(0.8, 1.2),
            shear=(-10, 10),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            p=0.7
        ),
        A.ElasticTransform(alpha=30, sigma=4, p=0.3),
        # Color transforms
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(std_range=(10, 50), p=0.4),
        A.Blur(blur_limit=3, p=0.3),
        A.Normalize(mean=(0,), std=(1,), max_pixel_value=255.0),
        ToTensorV2()
    ])

# Mean Teacher EMA update

@torch.no_grad()
def update_teacher_ema(teacher, student, alpha=0.999):
    """Exponential moving average update: θ̄ ← α·θ̄ + (1-α)·θ"""
    for param_t, param_s in zip(teacher.parameters(), student.parameters()):
        param_t.data.mul_(alpha).add_(param_s.data, alpha=1 - alpha)


# Learning rate schedule

def get_lr_schedule(epoch: int, config: Dict[str, Any]) -> float:
    """Linear warmup + cosine annealing."""
    if epoch < config["warmup_epochs"]:
        return config["lr_min"] + (config["lr_max"] - config["lr_min"]) * epoch / config["warmup_epochs"]
    progress = (epoch - config["warmup_epochs"]) / (config["num_epochs"] - config["warmup_epochs"])
    return config["lr_min"] + 0.5 * (config["lr_max"] - config["lr_min"]) * (1 + torch.cos(torch.tensor(progress * 3.1415926)))


def get_consistency_weight(epoch: int, config: Dict[str, Any]) -> float:
    """Consistency loss weight λ with optional ramp-up."""
    if config["consistency_rampup_epochs"] == 0:
        return config["consistency_weight"]
    
    if epoch < config["consistency_rampup_epochs"]:
        # Logistic ramp-up
        current = epoch
        rampup_length = config["consistency_rampup_epochs"]
        if current == 0:
            return 0.0
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase)) * config["consistency_weight"]
    
    return config["consistency_weight"]

# Training epoch (Dense FixMatch)

def train_epoch(student, teacher, labeled_loader, unlabeled_loader, optimizer, 
                loss_fn, metric_fn, scaler, device, config, epoch) -> Dict[str, float]:
    """Train one epoch with Dense FixMatch (supervised + unsupervised losses)."""
    student.train()
    teacher.eval()
    
    weak_aug = get_weak_augment()
    strong_aug = get_strong_augment()
    
    total_loss_sup = 0.0
    total_loss_unsup = 0.0
    total_dice = 0.0
    n_confident_pixels = 0
    n_total_pixels = 0
    
    optimizer.zero_grad()
    
    # Get consistency weight λ for current epoch
    lambda_u = get_consistency_weight(epoch, config)
    
    # Cycle through unlabeled data
    unlabeled_iter = iter(unlabeled_loader)
    
    for step, (x_l, y_l, labels_l) in enumerate(tqdm(labeled_loader, desc="Training")):
        x_l = x_l.to(device)
        y_l = y_l.to(device, dtype=torch.long)
        
        # PART 1: Supervised loss Ls on labeled data

        with torch.amp.autocast(device_type="cuda"):
            logits_l = student(x_l)
            if isinstance(logits_l, tuple):
                logits_l = logits_l[0]
            
            loss_sup = loss_fn(logits_l, y_l, labels_l)
        
        # PART 2: Unsupervised consistency loss Lu on unlabeled data

        loss_unsup = torch.tensor(0.0, device=device)
        
        if lambda_u > 0:
            try:
                x_u = next(unlabeled_iter).to(device)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                x_u = next(unlabeled_iter).to(device)
            
            B, C, H, W = x_u.shape
            
            # Convert to numpy for albumentations
            x_u_np = (x_u.cpu().numpy() * 255).astype('uint8')
            
            # Step 1: Weak augmentation α → Teacher → Pseudo-labels ȳ

            x_u_weak_list = []
            for i in range(B):
                aug = weak_aug(image=x_u_np[i, 0])
                x_u_weak_list.append(aug["image"])
            x_u_weak = torch.stack(x_u_weak_list).to(device)
            
            with torch.no_grad():
                logits_weak = teacher(x_u_weak)
                if isinstance(logits_weak, tuple):
                    logits_weak = logits_weak[0]
                
                # Generate pseudo-labels with confidence threshold τ
                probs = F.softmax(logits_weak, dim=1)  # (B, C, H, W)
                max_probs, pseudo_labels = probs.max(dim=1)  # (B, H, W)
                
                # Confidence mask: only pixels with prob ≥ τ
                conf_mask = max_probs >= config["pseudo_label_threshold"]
                
                n_confident_pixels += conf_mask.sum().item()
                n_total_pixels += conf_mask.numel()

            # Step 2: Strong augmentation A → Student → Predictions ỹ

            x_u_strong_list = []
            for i in range(B):
                aug = strong_aug(image=x_u_np[i, 0])
                x_u_strong_list.append(aug["image"])
            x_u_strong = torch.stack(x_u_strong_list).to(device)
            
            with torch.amp.autocast(device_type="cuda"):
                logits_strong = student(x_u_strong)
                if isinstance(logits_strong, tuple):
                    logits_strong = logits_strong[0]

                # Step 3: Consistency loss on confident pixels only

                if conf_mask.sum() > 0:
                    # Flatten spatial dims: (B, C, H, W) → (B*H*W, C)
                    logits_flat = logits_strong.permute(0, 2, 3, 1).reshape(-1, logits_strong.shape[1])
                    pseudo_flat = pseudo_labels.reshape(-1)
                    mask_flat = conf_mask.reshape(-1)
                    
                    # Loss only on confident pixels
                    loss_unsup = F.cross_entropy(
                        logits_flat[mask_flat],
                        pseudo_flat[mask_flat]
                    )
        
        # PART 3: Combined loss L = Ls + λ·Lu

        with torch.amp.autocast(device_type="cuda"):
            total_loss = (loss_sup + lambda_u * loss_unsup) / config["accum_steps"]
        
        if not torch.isfinite(total_loss):
            logging.warning(f"Non-finite loss at step {step}")
            optimizer.zero_grad()
            continue
        
        scaler.scale(total_loss).backward()
        
        if (step + 1) % config["accum_steps"] == 0:
            scaler.unscale_(optimizer)
            nn_utils.clip_grad_norm_(student.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
            # Update teacher via EMA
            update_teacher_ema(teacher, student, alpha=config["ema_decay"])
        
        # Metrics
        with torch.no_grad():
            dice = metric_fn(logits_l, y_l, labels_l)
        
        total_loss_sup += loss_sup.item()
        total_loss_unsup += loss_unsup.item() if isinstance(loss_unsup, torch.Tensor) else 0.0
        total_dice += dice.item()
    
    # Handle remaining gradients
    if len(labeled_loader) % config["accum_steps"] != 0:
        scaler.unscale_(optimizer)
        nn_utils.clip_grad_norm_(student.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        update_teacher_ema(teacher, student, alpha=config["ema_decay"])
    
    n = len(labeled_loader)
    conf_ratio = n_confident_pixels / n_total_pixels if n_total_pixels > 0 else 0.0
    
    return {
        "loss_sup": total_loss_sup / n,
        "loss_unsup": total_loss_unsup / n,
        "dice": total_dice / n,
        "lambda_u": lambda_u,
        "conf_ratio": conf_ratio
    }

# Validation epoch


def validate_epoch(model, loader, loss_fn, metric_fn, device) -> Dict[str, float]:
    """Validate one epoch (uses teacher model for evaluation)."""
    model.eval()
    total_loss, total_dice = 0.0, 0.0
    
    with torch.no_grad():
        for x, y, labels in tqdm(loader, desc="Validation"):
            x = x.to(device)
            y = y.to(device, dtype=torch.long)
            
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            
            loss = loss_fn(logits, y, labels)
            dice = metric_fn(logits, y, labels)
            
            total_loss += loss.item()
            total_dice += dice.item()
    
    n = len(loader)
    return {"loss": total_loss / n, "dice": total_dice / n}

# Main training loop


def train(config: Dict[str, Any]) -> None:
    """Semi-supervised training with Dense FixMatch."""
    
    # Defaults
    defaults = dict(
        # Data
        data_root="organseg/data",
        batch_size=4,
        accum_steps=16,
        num_workers=4,
        seed=42,
        
        # Optimization
        lr_max=1e-3,
        lr_min=1e-6,
        weight_decay=1e-4,
        grad_clip=1.0,
        
        # Training schedule
        num_epochs=250,
        warmup_epochs=10,
        patience=50,
        
        # Dense FixMatch hyperparameters
        pseudo_label_threshold=0.95,        # τ: confidence threshold
        consistency_weight=1.0,             # λ: unsupervised loss weight
        consistency_rampup_epochs=0,        # Ramp-up period (0 = no ramp-up)
        ema_decay=0.999,                    # Mean Teacher EMA decay rate
        
        # Checkpoints
        checkpoint_dir="../models",
        
        # Model
        encoder_name="efficientnet-b4",
        encoder_weights="imagenet",
        pooling="max",
        dropout=0.5,
        
        # Loss
        ce_weight=1.0,
        dice_weight=1.0,
        focal_weight=0.0,
        focal_gamma=2.0,
        tversky_alpha=0.3,
        tversky_beta=0.7,
        
        # Metric
        confidence_threshold=0.8
    )
    config = {**defaults, **config}
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for AMP training.")
    
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    
    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info("="*70)
    logging.info("DENSE FIXMATCH - Semi-Supervised Semantic Segmentation")
    logging.info("="*70)
    logging.info(f"[Device] {device}")
    logging.info(f"[Data] root={config['data_root']} | seed={config['seed']}")
    logging.info(f"[Model] DeepLabV3+ | encoder={config['encoder_name']}")
    logging.info(f"[Dense FixMatch]")
    logging.info(f"  - Pseudo-label threshold τ: {config['pseudo_label_threshold']}")
    logging.info(f"  - Consistency weight λ: {config['consistency_weight']}")
    logging.info(f"  - EMA decay: {config['ema_decay']}")
    logging.info(f"  - Ramp-up epochs: {config['consistency_rampup_epochs']}")
    logging.info(f"[Checkpoint] {checkpoint_dir}")
    logging.info("="*70)


    # Load data (same seed for consistent val split)

    train_loader, val_loader, _, num_classes = get_dataloaders(
        data_root=config["data_root"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        seed=config["seed"]
    )
    
    unlabeled_loader = get_unlabeled_loader(
        data_root=config["data_root"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        seed=config["seed"]
    )
    
    logging.info(f"[Data] Labeled: {len(train_loader.dataset)} | Unlabeled: {len(unlabeled_loader.dataset)}")
    
    # Models: Student & Teacher (Mean Teacher framework)

    student = smp.DeepLabV3Plus(
        encoder_name=config["encoder_name"],
        encoder_weights=config["encoder_weights"],
        in_channels=1,
        classes=num_classes,
        aux_params=dict(
            pooling=config["pooling"],
            dropout=config["dropout"],
            activation=None,
            classes=num_classes
        )
    ).to(device)
    
    # Teacher: copy of student (updated via EMA)
    teacher = smp.DeepLabV3Plus(
        encoder_name=config["encoder_name"],
        encoder_weights=config["encoder_weights"],
        in_channels=1,
        classes=num_classes,
        aux_params=dict(
            pooling=config["pooling"],
            dropout=config["dropout"],
            activation=None,
            classes=num_classes
        )
    ).to(device)
    
    # Initialize teacher with student weights
    teacher.load_state_dict(student.state_dict())
    
    # Teacher doesn't need gradients
    for param in teacher.parameters():
        param.requires_grad = False
    
    # Optimizer & scheduler
    optimizer = optim.AdamW(
        student.parameters(),
        lr=config["lr_max"],
        weight_decay=config["weight_decay"]
    )
    
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: get_lr_schedule(epoch, config) / config["lr_max"]
    )
    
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
    
    # Training loop
    scaler = torch.amp.GradScaler(device="cuda")
    best_dice = 0.0
    epochs_no_improve = 0
    
    for epoch in range(config["num_epochs"]):
        lr = optimizer.param_groups[0]['lr']
        logging.info(f"\n[Epoch {epoch+1}/{config['num_epochs']}] LR={lr:.2e}")
        
        train_metrics = train_epoch(
            student, teacher, train_loader, unlabeled_loader, optimizer, 
            loss_fn, metric_fn, scaler, device, config, epoch
        )
        
        # Validate using teacher model
        val_metrics = validate_epoch(teacher, val_loader, loss_fn, metric_fn, device)
        
        scheduler.step()
        
        logging.info(
            f"[Train] loss_sup={train_metrics['loss_sup']:.4f} | "
            f"loss_unsup={train_metrics['loss_unsup']:.4f} | "
            f"dice={train_metrics['dice']:.4f}"
        )
        logging.info(
            f"[Consistency] λ={train_metrics['lambda_u']:.3f} | "
            f"conf_ratio={train_metrics['conf_ratio']:.2%}"
        )
        logging.info(f"[Val] loss={val_metrics['loss']:.4f} | dice={val_metrics['dice']:.4f}")
        
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            epochs_no_improve = 0
            teacher.save_pretrained(checkpoint_dir / "best_model")
            logging.info(f"[Checkpoint] New best model (dice={best_dice:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config["patience"]:
                logging.info(f"[EarlyStopping] No improvement for {epochs_no_improve} epochs")
                break
    
    logging.info("="*70)
    logging.info(f"[Done] Best validation Dice = {best_dice:.4f}")
    logging.info("="*70)
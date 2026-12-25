"""Model factory, checkpoint I/O and the DINO ViT segmentation model.

All models take (B, 1, H, W) images in [0, 1] and return (B, num_classes, H, W) logits.

Allowed pre-training (challenge rules): ImageNet and DINOv2/DINOv3 (natural or
satellite images). Never plug weights trained on radiology (TotalSegmentator,
MedSAM, ...).
"""

# Basic imports
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

# External imports
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet RGB statistics collapsed to one gray channel
GRAY_MEAN, GRAY_STD = 0.449, 0.226

SMP_ARCHS = {"unet", "unetplusplus", "deeplabv3plus", "fpn", "upernet", "segformer", "manet", "linknet"}
ALIASES = {"deeplab": "deeplabv3plus", "dlv3p": "deeplabv3plus", "unetpp": "unetplusplus",
           "nestedunet": "unetplusplus"}


class InputNorm(nn.Module):
    """Normalize gray [0, 1] inputs with ImageNet statistics before the network."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - GRAY_MEAN) / GRAY_STD)


class LegacySmp(nn.Module):
    """Old checkpoints (smp `save_pretrained`, aux head): keep only the mask logits."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out[0] if isinstance(out, (tuple, list)) else out


def _conv_bn_relu(cin: int, cout: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResidualConvUnit(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1),
                                  nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DinoDPT(nn.Module):
    """DINOv2/DINOv3 ViT encoder (fine-tuned) + DPT-style decoder + full-res detail stem.

    - The gray image is resized to `img_size` (multiple of the patch size) and
      repeated to 3 channels with the backbone's own normalization.
    - Four evenly spaced transformer blocks are reassembled at strides
      4, 8, 16, 32 of the token grid scale, fused top-down (Ranftl et al., 2021).
    - A small CNN on the original 256x256 image restores fine boundaries,
      which matters for small organs since a 16px patch is coarse.
    """

    def __init__(self, backbone: str = "vit_small_patch16_dinov3.lvd1689m", num_classes: int = 55,
                 img_size: int = 512, features: int = 256, pretrained: bool = True,
                 drop_path_rate: float = 0.1, grad_checkpointing: bool = False) -> None:
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          dynamic_img_size=True, drop_path_rate=drop_path_rate)
        if grad_checkpointing:  # recompute blocks in backward: ~3x less activation memory
            self.backbone.set_grad_checkpointing(True)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        self.img_size = img_size

        depth = len(self.backbone.blocks)
        self.indices = [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        dim = self.backbone.embed_dim

        self.reassemble = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, features, 1), nn.ConvTranspose2d(features, features, 4, 4)),
            nn.Sequential(nn.Conv2d(dim, features, 1), nn.ConvTranspose2d(features, features, 2, 2)),
            nn.Conv2d(dim, features, 1),
            nn.Sequential(nn.Conv2d(dim, features, 1), nn.Conv2d(features, features, 3, 2, 1)),
        ])
        self.fuse = nn.ModuleList([ResidualConvUnit(features) for _ in range(4)])
        self.stem = nn.Sequential(_conv_bn_relu(1, 32), _conv_bn_relu(32, 32))
        self.head = nn.Sequential(_conv_bn_relu(features + 32, 64), nn.Conv2d(64, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        z = x.repeat(1, 3, 1, 1)
        if (h, w) != (self.img_size, self.img_size):
            z = F.interpolate(z, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        z = (z - self.mean) / self.std
        feats = self.backbone.forward_intermediates(z, indices=self.indices, intermediates_only=True)

        r = [m(f) for m, f in zip(self.reassemble, feats)]
        y = self.fuse[3](r[3])
        for i in (2, 1, 0):
            y = F.interpolate(y, size=r[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.fuse[i](y + r[i])

        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, self.stem(x)], dim=1))


def build_model(config: Dict[str, Any], num_classes: int = 55, pretrained: bool = True) -> nn.Module:
    """Build a model from a training config.

    smp archs: `model_name` in SMP_ARCHS with any smp encoder, including timm ones
    such as `tu-convnext_small.dinov3_lvd1689m`. ViT: `model_name="dino_dpt"` with
    `backbone` a timm DINOv2/v3 ViT name.
    """
    name = ALIASES.get(config["model_name"].lower(), config["model_name"].lower())

    if name == "dino_dpt":
        return DinoDPT(backbone=config.get("backbone", "vit_small_patch16_dinov3.lvd1689m"),
                       num_classes=num_classes, img_size=config.get("img_size", 512),
                       features=config.get("dpt_features", 256), pretrained=pretrained,
                       drop_path_rate=config.get("drop_path_rate", 0.1),
                       grad_checkpointing=config.get("grad_checkpointing", False))

    if name in SMP_ARCHS:
        kwargs = {}
        if name in {"unet", "unetplusplus"} and config.get("decoder_channels"):
            kwargs["decoder_channels"] = config["decoder_channels"]
        net = smp.create_model(name, encoder_name=config["encoder_name"],
                               encoder_weights=config["encoder_weights"] if pretrained else None,
                               in_channels=1, classes=num_classes, **kwargs)
        return InputNorm(net) if config.get("input_norm", "imagenet") == "imagenet" else net

    raise ValueError(f"Unknown model_name '{config['model_name']}'. Use one of {sorted(SMP_ARCHS)} or 'dino_dpt'.")


def param_groups(model: nn.Module, lr: float, encoder_lr_mult: float = 1.0) -> List[Dict[str, Any]]:
    """Encoder/backbone parameters get `lr * encoder_lr_mult` (pre-trained layers move less)."""
    enc, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (enc if ".encoder." in f".{n}" or ".backbone." in f".{n}" else rest).append(p)
    return [{"params": enc, "lr": lr * encoder_lr_mult, "lr_mult": encoder_lr_mult},
            {"params": rest, "lr": lr, "lr_mult": 1.0}]


def save_model(model: nn.Module, config: Dict[str, Any], path, extra: Optional[Dict[str, Any]] = None) -> None:
    """Save weights (`model.pt`), the full training config and optional metrics."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state = getattr(model, "module", model).state_dict()
    torch.save(state, path / "model.pt")
    with open(path / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    if extra:
        with open(path / "metrics.json", "w") as f:
            json.dump(extra, f, indent=2, default=float)


def load_model(path, device: str = "cpu") -> nn.Module:
    """Load a checkpoint saved by `save_model`, or a legacy smp `save_pretrained` folder."""
    path = Path(path)
    if (path / "model.pt").exists():
        with open(path / "config.json") as f:
            config = json.load(f)
        model = build_model(config, pretrained=False)
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    else:
        model = LegacySmp(smp.from_pretrained(str(path)))
    return model.to(device).eval()

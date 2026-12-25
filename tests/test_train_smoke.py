import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from organseg.data import collate_fn
from organseg.loss import SegCombinedLoss
from organseg.metrics import dice_annotated_only
from organseg.train_supervised import train_epoch, validate_epoch


def _loader():
    x = torch.rand(4, 1, 64, 64)
    y = torch.zeros(4, 64, 64, dtype=torch.long)
    y[:, 10:30, 10:30] = 2
    ds = [(x[i], y[i], [2, 5]) for i in range(4)]
    return DataLoader(ds, batch_size=2, collate_fn=collate_fn)


def test_one_epoch_on_cpu():
    torch.manual_seed(0)
    model = smp.Unet("resnet18", encoder_weights=None, in_channels=1, classes=55)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    config = {"accum_steps": 2, "grad_clip": 1.0}
    loss_fn = SegCombinedLoss()
    loader = _loader()

    tr = train_epoch(model, loader, opt, loss_fn, dice_annotated_only(), scaler, "cpu", config)
    va = validate_epoch(model, loader, loss_fn, "cpu")
    assert tr["loss"] > 0
    assert {"loss", "dice", "dice_per_image", "per_class"} <= set(va)


def test_train_end_to_end_tiny(tmp_path, data_root):
    from organseg.train_supervised import train
    res = train({"data_root": str(data_root), "model_name": "unet", "encoder_name": "resnet18",
                 "encoder_weights": None, "loss_name": "marginal", "n_folds": 5, "fold": 1,
                 "aug": "v2", "oversample_rare": 0.5, "ema_decay": 0.9, "num_epochs": 1,
                 "batch_size": 2, "accum_steps": 1, "num_workers": 0, "limit_batches": 2,
                 "checkpoint_dir": str(tmp_path)})
    assert "thresholds" in res
    assert (tmp_path / "unet_fold1" / "model.pt").exists()

import pytest

from organseg.config import list_configs, load_config
from organseg.models import build_model
from organseg.train_supervised import DEFAULTS


def test_inheritance_and_overrides():
    cfg = load_config("e03_aug_v2", fold=2)
    assert cfg["aug"] == "v2" and cfg["loss_name"] == "marginal"      # own + parent
    assert cfg["encoder_name"] == "efficientnet-b4"                    # grandparent
    assert cfg["run_name"] == "e03_aug_v2" and cfg["fold"] == 2
    assert not any(k.startswith("_") or k == "inherit" for k in cfg)


@pytest.mark.parametrize("name", list_configs())
def test_every_config_resolves_to_known_keys(name):
    cfg = load_config(name)
    unknown = set(cfg) - set(DEFAULTS)
    assert not unknown, f"{name}: unknown keys {unknown}"


@pytest.mark.parametrize("name", ["e01_baseline", "e05_unet_convnext_dinov3", "e06_dino_dpt_vitb"])
def test_config_models_build(name):
    build_model({**DEFAULTS, **load_config(name)}, pretrained=False)

# Organ Segmentation

Multi-organ segmentation (54 structures) on 2D CT slices with partial annotations,
for the [ENS Challenge Data n°165 (Raidium)](https://challengedata.ens.fr/challenges/165),
built on [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## Rules

No external radiological data and no model pre-trained on radiology
(TotalSegmentator, MedSAM, ...). Non-radiological pre-training (ImageNet, DINOv2,
SAM) is allowed. The test set is never used for tuning.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
pytest                      # data tests are skipped if the data is missing
```

Put the challenge files in `src/organseg/data/` (git-ignored):

```
annotated_labels.json   train-images/   train-labels.csv   test-images/
```

## Layout

| Module | Role |
|---|---|
| `data.py` | datasets, group k-fold (`similarity_groups`, `make_folds`), augmentations v1/v2, pseudo-label dataset, rare-organ sampling |
| `loss.py` | `MarginalLoss` (partial labels, + exclusion), legacy `SegCombinedLoss` |
| `models.py` | `build_model`: smp CNNs, U-Net on DINOv3 ConvNeXt, `DinoDPT` (DINOv2/v3 ViT + DPT); `save_model` / `load_model` |
| `train_supervised.py` | `train(config)`, `train_cv(config)` |
| `predict.py` | ensemble, post-processing, `submit` / `pseudo` / `evaluate` CLI |
| `config.py`, `configs/` | experiment configs with inheritance |
| `metrics.py` | official challenge Dice (`DiceAccumulator`) |

## Training on Kaggle

Template: [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb).


Store a GitHub token in **Add-ons → Secrets** as `GH_TOKEN`. Never paste it in a cell.
Kaggle installs the last *pushed* commit, so push before running.

```python
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GH_TOKEN")
!pip install -q git+https://{tok}@github.com/xavelche/organ-seg.git

from organseg import load_config, train, train_cv
DATA = "/kaggle/input/organseg/data"
train(load_config("e02_marginal", data_root=DATA))        # one fold
train_cv(load_config("e06_dino_dpt_vitb", data_root=DATA))  # 5 folds
```

Locally (CPU / Apple MPS), check that a config runs before launching it on Kaggle:

```python
train(load_config("e06_dino_dpt_vitb", limit_batches=2, num_epochs=1, num_workers=0))
```

## Evaluation

`organseg.metrics.DiceAccumulator` reproduces the organizers' metric: Dice per
organ and image (NaN when absent from both), averaged over images for each organ,
then over organs. On validation, organs not listed in `annotated_labels.json`
are ignored.

```python
from organseg.utils import eval_model
eval_model(model, val_loader, thresh=0.8)  # {"dice_annotated": ..., "dice_all": ...}
```

Ensembles, post-processing and submission:

```bash
python -m organseg.predict evaluate --models ckpt/A_fold0 ckpt/B_fold0 --n-folds 5 --fold 0
python -m organseg.predict pseudo   --models ckpt/A_fold0 --out pseudo_fold0.npz --conf 0.9
python -m organseg.predict submit   --models ckpt/*_fold* --threshold 0.5 --min-size 20 --out submission.csv
```

Log every run in [`experiments.md`](experiments.md).

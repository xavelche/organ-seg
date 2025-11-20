# Organ Segmentation

Multi-organ segmentation for partially annotated CT scans using [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch).

Developed for the [ENS Challenge Data](https://challengedata.ens.fr/participants/challenges/165/).

## Usage

```python
from organseg import train

train({"data_root": "data", "num_epochs": 250})
```
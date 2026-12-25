# Experiments

One change per experiment. Validation: `deeplab-7` used the random split of the 800 labeled images
(`get_dataloaders(seed=42, val_ratio=0.2)`: 640 train / 160 val).

**Dice** = official challenge aggregation (mean over images per organ, then
over the 54 organs), unannotated organs ignored. **Dice/img** = mean over
organs per image, then over images (what the repo reported before 2026-12-25;
kept for comparison only).

The random split puts adjacent slices of the same patient on both sides
(244/800 labeled images have a neighbour with similarity > 0.95, while the test
set has none above 0.955). New runs use `n_folds=5`: group k-fold on
near-duplicate groups, rare organs spread over folds.

Never tune on the test set. Public score = leaderboard, filled in by hand.

| Date | Name | Change vs previous | Config / seed | Thr | Dice (val) | Dice/img (val) | Public |
|---|---|---|---|---|---|---|---|
| 2026-12-25 | `deeplab-7` (baseline) | — | DeepLabV3+ / EfficientNet-B4 (ImageNet), `SegCombinedLoss` CE+Tversky, H+V flips, seed 42, **random split** | 0.8 | 0.491 | 0.529 | ? |
| 2026-12-25 | `deeplab-7` + post-proc | components < 20 px removed | same checkpoint, `predict evaluate` | 0.5 | 0.514 | | ? |
| 2026-12-26 | `e01_baseline` | group 5-fold, fold 0 (new reference) | `configs/e01_baseline.json`, seed 42, Kaggle T4, 112 min | 0.8 | 0.530 (0.537 @0.5) | | ? |

## Roadmap (group 5-fold, fold 0 unless noted)

Configs live in `src/organseg/configs/`; each one inherits the previous and
changes one thing. Run with `train(load_config("<name>", data_root=DATA))`.
If a step does not help, point the next config's `"inherit"` to the last winner.

| Step | Config | Change | Expected (from literature / other teams) | Dice fold 0 |
|---|---|---|---|---|
| 1 | `e01_baseline` | Your Kaggle recipe on the group split (new reference) | below 0.49: the random split was leaking | 0.530 @0.8 / 0.537 @0.5 |
| 2 | `e02_marginal` | Marginal loss | largest single gain (0.15 → 0.45 for alexandretranie) | |
| 3 | `e03_aug_v2` | No flips, random erasing | +0.01 to +0.03 | |
| 4 | `e04_exclusion` | + exclusion loss | small, uncertain | |
| 5 | `e05_unet_convnext_dinov3` | U-Net + DINOv3 ConvNeXt-S | strong encoder | |
| 6 | `e06_dino_dpt_vitb` | DINOv3 ViT-B/16 + DPT (fine-tuned) | +0.04 for alexandretranie | |
| 7 | `e07_ema` | EMA weights | small, stabilizes | |
| 8 | `e08_rare` | Rare-organ oversampling | organs 2, 25, 26 at 0 today, each = 1/54 of the score | |
| 9 | `e09_pseudo` | Out-of-fold pseudo-labels (1200 images) | +0.04 for alexandretranie | |
| 10 | — | 5-fold of the 2 best configs, ensemble CNN + ViT, threshold + min-size tuned on OOF | +0.01 to +0.02 | |

Target: beat 0.59 (best known score without external data).

## Notes

### Baseline `deeplab-7`, evaluated 2026-12-25

- Same checkpoint at other confidence thresholds: 0.0 → 0.444, 0.25 → 0.469,
  0.5 → 0.496, 0.8 → 0.491. Picked on val, so optimistic.
- Scored on all organs (unannotated ones counted as FP): 0.267.
- Weak organs (Dice @0.8): 2, 25, 26 at 0.00; 27 at 0.08; 40 at 0.10. Classes 25
  and 26 appear in only 6 labeled images.
- The exact training config of `deeplab-7` was not saved. From now on, log the
  full config for every run.

### Semi-supervised: Dense FixMatch dropped (2026-12-25)

Online FixMatch (EMA teacher, confidence-thresholded consistency) underperformed
supervised training in our runs, as SwinViT + SimMIM did for MauroAbidalCarrer.
The unlabeled images are used through offline out-of-fold pseudo-labels instead
(`e09_pseudo`, +0.038 for alexandretranie). Code archived on branch
`archive/fixmatch-semi-supervised`.

### `e01_baseline` (2026-12-26)

- Thresholds: 0.0 → 0.482, 0.25 → 0.499, 0.5 → 0.537, 0.8 → 0.530.
- Higher than `deeplab-7` (0.491) despite the leak-free split, against my
  prediction. Not directly comparable: different validation images (fold 0 vs
  random 160) and `deeplab-7`'s exact config is unknown. Fold 0 is the reference
  from now on.
- 112 min on one T4: about 5 runs per week within Kaggle's 30 GPU hours.

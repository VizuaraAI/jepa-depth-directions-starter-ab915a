# Experiment log

Copy this file to `experiments/log.md`. Fill in one row per run, on the day you run it.

## 1. DINOv2 reproduction

| Date | Seed | SA delta1 (four-layer probe) | Team's number | Match? | Notes |
|---|---|---|---|---|---|
| | 8 | | | | |

## 2. Main runs: one row per probe (fills Table 1)

Full score, k = 0 score and k95 come from `outputs/report/summary.csv`.

| Date | Model | Layer | Seed | delta1 full (%) | delta1 at k = 0 (%) | k95 | Random control stays low? | Notes |
|---|---|---|---|---|---|---|---|---|
| | DINOv2 ViT-L/14 | 1/4 (L6) | 8 | | | | | |
| | DINOv2 ViT-L/14 | 1/2 (L12) | 8 | | | | | |
| | DINOv2 ViT-L/14 | 3/4 (L18) | 8 | | | | | |
| | DINOv2 ViT-L/14 | end (L24) | 8 | | | | | |
| | DINOv2 ViT-L/14 | all four | 8 | | | | | |
| | MAE ViT-L/16 | 1/4 (L6) | 8 | | | | | |
| | MAE ViT-L/16 | 1/2 (L12) | 8 | | | | | |
| | MAE ViT-L/16 | 3/4 (L18) | 8 | | | | | |
| | MAE ViT-L/16 | end (L24) | 8 | | | | | |
| | MAE ViT-L/16 | all four | 8 | | | | | |
| | I-JEPA ViT-H/14 | 1/4 (L8) | 8 | | | | | |
| | I-JEPA ViT-H/14 | 1/2 (L16) | 8 | | | | | |
| | I-JEPA ViT-H/14 | 3/4 (L24) | 8 | | | | | |
| | I-JEPA ViT-H/14 | end (L32) | 8 | | | | | |
| | I-JEPA ViT-H/14 | all four | 8 | | | | | |
| | V-JEPA 2 ViT-L | 1/4 (L6) | 8 | | | | | |
| | V-JEPA 2 ViT-L | 1/2 (L12) | 8 | | | | | |
| | V-JEPA 2 ViT-L | 3/4 (L18) | 8 | | | | | |
| | V-JEPA 2 ViT-L | end (L24) | 8 | | | | | |
| | V-JEPA 2 ViT-L | all four | 8 | | | | | |

## 3. Repeat seeds, four-layer probe only

| Date | Model | Seed | delta1 full (%) | k95 | Same k95 as seed 8? |
|---|---|---|---|---|---|
| | DINOv2 ViT-L/14 | 9 | | | |
| | DINOv2 ViT-L/14 | 10 | | | |
| | MAE ViT-L/16 | 9 | | | |
| | MAE ViT-L/16 | 10 | | | |
| | I-JEPA ViT-H/14 | 9 | | | |
| | I-JEPA ViT-H/14 | 10 | | | |
| | V-JEPA 2 ViT-L | 9 | | | |
| | V-JEPA 2 ViT-L | 10 | | | |

## 4. What surprised me

One or two sentences per session. These notes become the analysis section.

- 

# Layer share, in the layout of Table 2 (Zhou et al., ECCV 2026)

Contribution (%) of each layer to the four-layer probe. Each row sums to 100.
Notebook 05 writes the same table to `outputs/report/table_layer_share.csv`.

| Model | 1/4 | 1/2 | 3/4 | end |
|---|---|---|---|---|
| DINOv2 ViT-L/14 | XX.X | XX.X | XX.X | XX.X |
| MAE ViT-L/16 | XX.X | XX.X | XX.X | XX.X |
| I-JEPA ViT-H/14 | XX.X | XX.X | XX.X | XX.X |
| V-JEPA 2 ViT-L | XX.X | XX.X | XX.X | XX.X |

Token size (`feature_rms`) per layer, to read the shares with care:

| Model | 1/4 | 1/2 | 3/4 | end |
|---|---|---|---|---|
| DINOv2 ViT-L/14 | X.XX | X.XX | X.XX | X.XX |
| MAE ViT-L/16 | X.XX | X.XX | X.XX | X.XX |
| I-JEPA ViT-H/14 | X.XX | X.XX | X.XX | X.XX |
| V-JEPA 2 ViT-L | X.XX | X.XX | X.XX | X.XX |

For comparison, the paper's own Table 2. It used other training data, the CLS token for DINOv2, and slightly earlier MAE layers, so expect a similar pattern and not equal numbers.

| Model | l6 | l12 | l18 | l24 |
|---|---|---|---|---|
| DINOv2 | 17.2 | 35.8 | 36.7 | 10.3 |
| iBOT | 26.9 | 28.4 | 22.4 | 22.3 |
| MAE | 19.5 | 28.4 | 32.7 | 19.4 |

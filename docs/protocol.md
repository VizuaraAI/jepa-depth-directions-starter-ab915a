# The protocol, and where it differs from Geosubprobe

Use this page when writing the method section, and whenever someone asks "why is your number different?".

## Fixed choices

| Choice | Value |
|---|---|
| Models | DINOv2 ViT-L/14, MAE ViT-L/16, I-JEPA ViT-H/14, V-JEPA 2 ViT-L; all frozen |
| Tokens | patch tokens from the block output; no CLS token; no final LayerNorm |
| Layers | a quarter, half, three quarters, end: blocks 6/12/18/24 (ViT-L), 8/16/24/32 (ViT-H) |
| Image | 480 x 480 centre crop, ImageNet normalisation, padded to 490 for patch size 14 |
| Probe | one linear layer to 256 depth bins (0.001 to 10 m) |
| Training | AdamW, learning rate 5e-4, batch 8, 10 epochs, 1.5 warm-up epochs, seed 8 |
| Subspace test | k = 0, 1, 2, 4, 8, 16, 32, 64, 128; top k, random k, all except top k |
| Score | delta1, per image, then averaged over the 654 test images |
| Recovery | (score at k - score at 0) / (full score - score at 0) |
| k95 | smallest tested k with recovery of at least 95%, otherwise "above 128" |

If the full score is less than 0.01 above the k = 0 score, there is no depth signal to recover, and k95 is reported as "not defined".

## Differences from Geosubprobe

1. **Training data.** They train on the GeoNet version of NYU (tens of thousands of frames). We train on the 795 labeled training images. This is the main reason our delta1 is not their 0.916.
2. **No CLS token.** Their DINOv2 config (`output: dense-cls`) appends the CLS token to every patch. We use patch tokens only, because I-JEPA and V-JEPA 2 have no CLS token.
3. **No augmentation.** They use colour jitter and random crops. Cached features are fixed, so we cannot.
4. **Shuffled training order.** Their loader does not shuffle: it tests for the split name `train`, while training uses `trainval`. We shuffle, with a fixed seed.
5. **MAE layers.** Their MAE wrapper reads one block early. It indexes a list whose first entry is the patch embedding, so "layer 23" is the output of block 23 and not 24. We read blocks 6, 12, 18 and 24, the same relative depths as the other models.
6. **Order of two steps in the probe.** They enlarge the features 4x and then apply the linear layer. We apply the linear layer first. Both steps are linear, so the result is the same, with far less memory (`tests/test_core.py` checks this).
7. **Far fewer training steps.** We keep their 10 epochs, but an epoch of 795 images is much shorter than theirs: about 1,000 steps in total, against tens of thousands.

## Open question: are 10 epochs enough?

The team has not checked this. The subspace test assumes that the probe has finished learning, and shallow layers are the ones to watch: DINOv2's tokens at block 6 are about 60 times smaller than at block 24, so that probe learns slowly.

Look at the loss curves in notebook 03 for DINOv2 first. If any curve is still falling clearly at the last epoch, post the plot on the portal **before** the main runs. If the number of epochs changes, it changes for all models and layers, and the DINOv2 reproduction is run again.

## Details specific to the JEPA models

- **V-JEPA 2 positions.** The Hugging Face model computes positions from `config.crop_size` (256), not from the image. With a 480-pixel image it would use wrong positions and give no error. We load the model with `crop_size=480`.
- **V-JEPA 2 on single images.** It is a video model that reads two frames at a time, so we repeat the image twice. This gives one set of 30 x 30 tokens.
- **I-JEPA normalisation.** The preprocessor file on Hugging Face says mean 0.5, std 0.5. Meta's training code uses the ImageNet values. We follow the training code.
- **I-JEPA positions.** Trained at 224 pixels, so its 16 x 16 position grid is interpolated to 35 x 35. DINOv2 does the same from its own grid. MAE's fixed positions are recomputed for 30 x 30, as in Geosubprobe.

## Reading the layer share with care

The layer share is the share of squared probe weights that sits on each layer (Eq. 5 of the ECCV paper). It does not correct for the size of the tokens. DINOv2's tokens are far larger at the last block than at block 6, and a layer with large tokens needs smaller weights for the same effect. The kit saves `feature_rms` next to each share, so report both.

## CascadeJEPA uses a different recovery formula

CascadeJEPA divides the score at k by the full score. We first subtract the k = 0 floor from both. Their 99.5% at rank 4 and our recovery at k = 4 are therefore not directly comparable. The raw scores are in the CSV files, so you can compute both.

# Instructions for the coding agent

You are helping Saurabh Verma, who has long industry experience in AI and is new to research papers and to representation probing. Explain results in plain words, keep notebooks step by step, and say what each number means.

## Goal

Measure how many linear directions hold depth in four frozen encoders (DINOv2 ViT-L/14, MAE ViT-L/16, I-JEPA ViT-H/14, V-JEPA 2 ViT-L), layer by layer, for a four-page ICLR 2027 workshop paper due around 1 February 2027.

## Rules that must not be broken

- **The protocol is approved and fixed.** Do not change models, layers, k values, metric, recovery formula or probe settings. See `docs/protocol.md`. If a change seems necessary, stop and ask Saurabh to raise it on the portal.
- **Identical settings for all models.** Never tune anything for one model.
- **Never choose settings by looking at test scores.** The 654 test images are for the final measurement only.
- **Never write a number into the paper or the log that did not come from a file in `outputs/`.**
- **Patch tokens only.** No CLS token for any model.
- Do not download the GeoNet zips and do not use Geosubprobe's `NYU_geonet` loader.
- Do not install Geosubprobe's `requirements.txt`. Its pins have no Python 3.13 builds.
- Report what was observed. With one or two models per family, do not write that the training objective causes a pattern.

## Layout

- `configs/default.yaml`: all settings
- `src/depthdirs/`: `data.py`, `encoders.py`, `cache.py`, `probe.py`, `subspace.py`, `report.py`; command line in `__main__.py`
- `notebooks/00` to `05`: thin wrappers around `src/`. Put logic in `src/`, not in notebooks
- `experiments/log_template.md`: one row per run
- Geosubprobe is cloned to `/content/Geosubprobe` at a fixed commit. Do not edit it

## Environment

Google Colab, Python 3.13, L4 GPU. Each notebook has its own machine. `/content` is lost when the session ends; `/content/drive/MyDrive/depth_directions` is kept. Drive has only 15 GB, so respect `drive_budget_gb`.

## Conventions

- Layers are counted from 1 and mean "output of this block": `L24` is the last block of a ViT-L. `all4` is the four-layer probe.
- Every step skips finished work and must stay safe to run again.
- Run `python -m pytest -q tests` after changing anything in `src/`.
- Keep code short and readable. No new dependency without a reason.

## Next steps

1. Notebook 00, then 01. Post the `SA delta1` line on the portal and wait for the comparison with the team's number.
2. Notebooks 02 to 05 for all four models, one seed.
3. January: seeds 9 and 10 for the four-layer probe only (`REPEAT_SEEDS = True`).
4. Fill the tables in `paper/main.tex` from `outputs/report/`.

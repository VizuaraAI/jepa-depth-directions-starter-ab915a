# How many directions hold depth?

Saurabh, this is the starter code for your project. It measures how many linear directions hold depth inside four frozen vision encoders (DINOv2, MAE, I-JEPA, V-JEPA 2), layer by layer, with one identical protocol.

The probe, loss and metric are the ECCV 2026 paper's own code ([Geosubprobe](https://github.com/Zhou-Weichen/Geosubprobe)). This repo adds the two JEPA models, feature caching, and the full subspace test.

## Start here

1. Unzip this folder and put it in **My Drive**, so that the path is `My Drive/jepa-depth-directions-starter`.
2. Open `notebooks/00_setup.ipynb` in Colab (double-click it in Drive).
3. Choose the **L4 GPU** (Runtime > Change runtime type) and a **fresh runtime** (Runtime > Disconnect and delete runtime).
4. Run the cells from top to bottom, then go on to the next notebook.

| Notebook | What it does | What you should see |
|---|---|---|
| `00_setup` | installs, prepares your NYU file | `795` and `654` images, `10 passed` |
| `01_reproduce_dinov2` | trains one probe on DINOv2 | one `SA delta1` line to post on the portal |
| `02_cache_features` | saves patch tokens of each model | four PCA pictures per model that follow the scene |
| `03_train_probes` | 5 probes for each of 4 models | 20 falling loss curves |
| `04_subspace_test` | the main experiment, with controls | one k95 per probe |
| `05_plots` | tables and figures for the paper | Table 1, Table 2, Figure 2 |

Every notebook can be stopped and run again. Finished work is skipped.

## Where things are stored

- **Google Drive** (`My Drive/depth_directions/`): NYU arrays, trained probes, results, and up to 11 GB of cached features. This survives the session.
- **Colab session disk** (`/content/depth_directions/`): the full feature cache. This disappears with the session.

Each Colab notebook runs on its own machine, so the session disk of one notebook is not visible in the next. The code handles this: it copies what is on Drive and extracts the rest again.

| Model | Train (795) | Test (654) | Total | Fits in 11 GB? |
|---|---|---|---|---|
| DINOv2 ViT-L/14 | 8.0 GB | 6.6 GB | 14.5 GB | training part only |
| MAE ViT-L/16 | 5.9 GB | 4.8 GB | 10.7 GB | yes |
| I-JEPA ViT-H/14 | 10.0 GB | 8.2 GB | 18.2 GB | training part only |
| V-JEPA 2 ViT-L | 5.9 GB | 4.8 GB | 10.7 GB | yes |

The four together need 54 GB, so keep one model at a time on Drive. To make room, call `clear_cache(cfg, "dinov2")` and then **empty the Drive Trash**, because deleted files still count.

If your Drive is nearly full, set `mirror_to_drive: false` in `configs/default.yaml`. Everything still works. The features are extracted again in each session, and only probes and results go to Drive.

## What is in the folder

```
configs/default.yaml     every setting, fixed before the main runs
notebooks/               the six steps above
src/depthdirs/
  data.py                NYU labeled set: 795 train, 654 test
  encoders.py            the four frozen models behind one interface
  cache.py               saves and restores patch tokens
  probe.py               trains the 256-bin linear probe
  subspace.py            top k, random k, all except top k; recovery; k95; layer share
  report.py              tables and figures
scripts/                 the same steps from the command line
experiments/             log and results templates
docs/protocol.md         every choice, and where we differ from Geosubprobe
tests/                   ten quick checks, no GPU needed
```

If you read only one file, read `src/depthdirs/subspace.py`. It is the experiment.

## From the command line

In a Colab cell, after notebook 00:

```bash
!bash scripts/run_dinov2.sh    # the DINOv2 reproduction
!bash scripts/run_all.sh       # all four models, one seed, then tables and plots
!bash scripts/run_seeds.sh     # January: two more seeds, four-layer probe only
```

## If something goes wrong

| You see | Do this |
|---|---|
| `GPU: NONE` | Runtime > Change runtime type > L4 GPU |
| `CUDA out of memory` | Disconnect and delete the runtime, then start again: another notebook may hold memory |
| `was cached with different settings` | A setting changed since caching. Delete the folder named in the message |
| `was trained with other settings` | Same for probes. Move the old probe away if you want to keep it |
| Drive says it is full | `clear_cache`, then empty the Trash |
| numpy or scipy fails to install | You ran Geosubprobe's `requirements.txt`. Its pins do not exist for Python 3.13. Start a fresh runtime and use notebook 00 |

## What has been tested, and what has not

The team tested this code on a machine without a GPU, with Python 3.13 and current package versions:

- The DINOv2 wrapper gives exactly the same tokens as Geosubprobe's. The MAE positions, the I-JEPA output at 224 pixels and the V-JEPA 2 position grid were checked against the released models.
- Notebooks 00, 01 and 02 ran from start to finish on 40 real NYU images. Notebook 03 was stopped part way: it had trained the DINOv2 probes and four MAE probes.
- Notebooks 04 and 05 have **not** been run as notebooks. Their functions were only checked on random numbers.
- Nothing has been run on Colab or on an L4 GPU yet, and the Drive steps were tested with an ordinary folder. If a cell fails there, post the error on the portal.

Whether 10 training epochs are enough is still open: see `docs/protocol.md`.

## Credits

Geosubprobe (Zhou et al., ECCV 2026) and Probe3D (El Banani et al., CVPR 2024), both under the MIT License. Cite both.

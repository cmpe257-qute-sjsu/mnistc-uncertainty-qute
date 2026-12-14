# QUTE Uncertainty Estimation on MNIST / MNIST-C

CMPE 257 group project. We evaluate a QUTE-style single-pass ensemble for
uncertainty estimation against softmax confidence, MC Dropout and a small deep
ensemble, measuring calibration and accuracy-drop detection under corruption.

Paper: Ghanathe & Wilton, *QUTE: Quantifying Uncertainty in TinyML models with
Early-exit-assisted ensembles for model-monitoring*, ICML 2025, PMLR 267,
pp. 19286–19306. <https://proceedings.mlr.press/v267/ghanathe25a.html>

## Team

| Person | Owns |
|---|---|
| Abirami Adaikappan | Data, preprocessing, splits, ID+CID streams, detection pipeline |
| Anusha Tulasi | BASE / MC Dropout / deep ensemble, metric functions, prediction script, cost table |
| Smitha Soman (lead) | Shared CNN, QUTE model and trainer, weight-transfer ablation, calibration summary, significance tests, small-CNN experiment, live demo |

Final report: `report/QUTE_Final_Report.pdf`. Presentation slides: `report/QUTE_Slides.pdf`.

## Setup

```bash
git clone https://github.com/cmpe257-qute-sjsu/mnistc-uncertainty-qute.git
cd mnistc-uncertainty-qute

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS:    source .venv/bin/activate

pip install -r requirements.txt
```

## Verify your environment

```bash
python tests/smoke_test.py
```

It prints a FINGERPRINT block (split indices, one batch of images and labels,
training mean). All three of us got identical values before training. If yours
differ, compare torchvision versions first.

## Data

- **MNIST** downloads automatically through torchvision the first time
  `data/prepare_mnist.py` runs. The 50,000 / 10,000 train/validation split
  (seed 0) is committed in `data/manifests/mnist_split.npz`.
- **MNIST-C** is not in git because it is too large for GitHub (`mnist_c.zip`
  is about 247 MB; GitHub's file limit is 100 MB). Download `mnist_c.zip` from
  the official Zenodo record, <https://zenodo.org/records/3239543>
  (md5 `4b34b33045869ee6d424616cd3a65da3`), and extract it into `data/mnist_c/`.

Check that both are in place:

```bash
python -m data.prepare_mnist
python -m data.prepare_mnistc
```

## Trained models and saved predictions

Checkpoints and per-condition prediction files are too large for git. They are
shared here (view-only): <https://drive.google.com/drive/folders/1-PKDeA2AfdL_AdfzLZ6baSF1NZkKkY65?usp=drive_link>

You do not need them to check our numbers. Every table and figure in the report
comes from the CSVs committed in `results/`:

| File | Contents |
|---|---|
| `results/tables/calibration_summary.csv` | Accuracy, NLL, Brier, ECE (clean and MNIST-C mean) |
| `results/detection/detection_per_stream.csv` | AUPRC per stream (AP and 11-point) |
| `results/detection_delay/delay_summary.csv` | Detection delay at 1% clean false alarms |
| `results/tables/significance.csv` | Paired bootstrap CIs |
| `results/tables/cost_table.csv` | Parameters, passes, CPU latency |
| `results/small_cnn/` | Same tables for the exploratory small CNN |

To use the Drive files instead of retraining, unzip them into checkpoints/ and results/preds/conditions/ 
and skip steps 1 and 2 below.

## Reproduce the results

All settings come from `configs/base.yaml`. Training runs on CPU; seeds are
11, 22 and 33.

```bash
# 1. Train every method (3 seeds each)
python -m baselines.base
python -m baselines.mc_dropout
python -m baselines.ensemble
python -m qute.train
python -m qute.train --no-transfer          # weight-transfer ablation

# 2. Predict every model on clean MNIST + 15 MNIST-C corruptions (once)
python -m eval.predict_conditions

# 3. Metrics, all computed from the saved predictions
python -m eval.summarize_calibration        # results/tables/calibration_*.csv
python -m eval.run_detection_all            # results/detection/
python -m eval.detection_delay              # results/detection_delay/
python -m eval.significance                 # results/tables/significance.csv
python -m eval.cost_table                   # results/tables/cost_table.csv
```

The exploratory small-CNN run uses the same commands with
`configs/small_cnn.yaml` in place of `configs/base.yaml` (we ran it in a
separate git worktree so the main results were untouched); its tables are in
`results/small_cnn/`. The exact commit, config version and seed of every run
are in `RUNLOG.md`. CPU training is not bit-for-bit reproducible across
machines; expect differences of about 0.2 accuracy points.

## Live demo (shown in the presentation)

The demo is a static web page. It needs no server, no Python and no internet.

1. Open `demo/index.html` in any browser (double-click it on Windows, or run
   `open demo/index.html` on macOS).
2. Use the three tabs: **Detection** (window accuracy vs. confidence on each
   corruption stream), **Calibration** (reliability diagrams) and **Ablation**
   (QUTE with and without weight transfer).

The page reads `demo/demo_data.js`, which is committed. To rebuild it from your
own saved predictions (after step 2 above):

```bash
python -m eval.export_demo_data                      # seed 11, as presented
python -m eval.export_demo_data --display-seed 22    # another seed
```

## Layout

| Folder | Contents | Owner |
|---|---|---|
| `configs/` | Frozen protocol settings. `base.yaml` is authoritative. | All |
| `data/` | Loading, preprocessing, split indices, stream manifests. No image files. | Abirami |
| `models/` | Shared CNN, QUTE early exits and output blocks. | Smitha |
| `baselines/` | BASE, MC Dropout, deep ensemble. | Anusha |
| `qute/` | QUTE trainer, weight transfer, ablation switch. | Smitha |
| `experiments/` | Width sweep used to pick the small CNN. | Smitha |
| `eval/` | Metrics, prediction, detection, delay, significance, cost, demo export. | All |
| `demo/` | Live demo page from the presentation. | Smitha |
| `tests/` | Smoke test and implementation checks. | All |
| `results/` | Committed result tables (CSV). | All |
| `report/` | Final report and slides (PDF). | All |

We did not use notebooks; everything runs from the scripts above.

## Rules we agreed on

- `configs/base.yaml` is the only place protocol settings live. Do not override
  them inside a training script. To change one, edit the file, bump
  `config_version`, and tell the team.
- Datasets and checkpoints stay out of git. MNIST-C is a few hundred MB.
- Interface owners: Abirami owns data identity, Smitha owns the CNN definition,
  Anusha owns the metrics. Changing any of these needs a version note and a review.
- We worked on branches with pull requests for all code changes
- Record commit hash, config version and seed for every run in `RUNLOG.md`.

## Known deviations from the paper

The full list, with reasons, is in `RUNLOG.md` and Table I of the report.

| Setting | Paper | Ours | Why |
|---|---|---|---|
| ECE binning | Equal-width bins | 15 equal-mass bins | Confidences cluster near 1, so equal-width bins are badly imbalanced. The paper itself criticizes ECE binning in Appendix C. |
| Validation split | Not specified | 50,000 / 10,000, seed 0 | Validation NLL is logged every epoch to report it and spot overfitting, and is used for tuning. It does not pick the checkpoint. |

## Things that will surprise you

- The paper's MNIST model reports a class-weighted F1 of about **0.91**. Ours
  reaches about 97% clean accuracy, so it is less overconfident. The
  small-CNN experiment (about 91%) tests how much that matters.
- MNIST-C ships an **identity** set that is uncorrupted data. It is not one of
  the 15 corruptions — keep it out of corruption averages.
- QUTE trains **slower** than the baselines because of the per-batch weight copy.
- At inference QUTE drops the early exits **and** the network's original output
  block. Forgetting the second one is the easiest silent mistake here.

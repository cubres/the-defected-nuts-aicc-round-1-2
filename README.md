# The Defected Nuts — AICC Round 1-2

> Unsupervised **defect detection on nut images** for the Kaggle competition
> [**The Defected Nuts | AICC Round 1-2**](https://www.kaggle.com/competitions/the-defected-nuts-aicc-round-1-2).

[![Competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/the-defected-nuts-aicc-round-1-2)

---

## The problem

A classic **anomaly-detection / defect-localization** task:

- You are given **only photos of good (normal) nuts** for training — no examples of defects.
- For each **test** nut you must output a per-pixel **anomaly map** (how defective each
  pixel looks), as a `1024 × 1024` `uint8` heatmap.
- The model must therefore learn *"what a normal nut looks like"* and flag anything that
  deviates from it (cracks, cuts, holes, contamination).

| | |
|---|---|
| **Task** | Unsupervised anomaly segmentation (train on normal only) |
| **Input** | RGB nut images |
| **Output** | `1024 × 1024` `uint8` anomaly map per test image (70 images) |
| **Metric** | **AUPRO** (Area Under the Per-Region Overlap curve) — a global threshold sweep, so anomaly scores must be comparable *across* images |
| **Rule** | Only a **pretrained ResNet-18** (ImageNet) is allowed as the backbone |

## Approach — PaDiM

This baseline uses **PaDiM** (*Patch Distribution Modeling*) on top of a frozen,
pretrained **ResNet-18** — no training of our own:

1. **Describe every patch.** Run each nut through ResNet-18 and read out features from
   `layer1/2/3` (fine + medium + coarse), resized onto a common `28 × 28` grid →
   `448` features per patch. Keep a random `100` of them (faster, numerically stable).
2. **Learn "normal".** For each of the `28 × 28` patch locations, fit a multivariate
   Gaussian (mean + covariance) over all `431` normal training nuts.
3. **Score test patches** by **Mahalanobis distance** from that normal distribution.
4. **Post-process:** upscale to `1024 × 1024`, Gaussian-blur, then normalize to `0–255`
   with a **global** scale clipped at the 99.9th percentile (so AUPRO's global threshold
   is fair across images).

Full walkthrough lives in the notebook.

## Repo structure

```
.
├── aicc-baseline-the-defected-nuts.ipynb   # the full solution (4 cells: extract → fit → score → submit)
├── kernel-metadata.json                    # Kaggle kernel config (auto-generated)
├── README.md
└── data/                                    # competition images (NOT committed; download from Kaggle)
```

> `data/` and the ~92 MB `submission.csv` are intentionally **git-ignored** — pull the
> data from the competition's *Data* tab.

## Run it locally

```bash
pip install torch torchvision opencv-python pillow matplotlib pandas tqdm
# place the competition data under ./data/train and ./data/test, then run all cells:
jupyter notebook aicc-baseline-the-defected-nuts.ipynb
```

The last cell writes `submission.csv` (base85-encoded `uint8` anomaly maps, 70 rows).

## Run / submit on Kaggle

This notebook is also published as a Kaggle kernel. To reproduce there:

1. Open the kernel and attach the competition as a data source.
2. Adjust the data paths to Kaggle's mount, e.g.
   `data/train` → `/kaggle/input/the-defected-nuts-aicc-round-1-2/train`.
3. Run all → **Submit to Competition** on the output.

## Submission format

`submission.csv` with two columns:

| column | meaning |
|--------|---------|
| `id`   | test image index `0…69` |
| `data` | the `1024×1024` `uint8` anomaly map, `base85`-encoded bytes |

---

*Team: the-defected-nuts · Kaggle: `prvsiyan`*

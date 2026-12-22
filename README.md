# The Defected Nuts: finding defects on photos of nuts

A solution for the Kaggle competition [The Defected Nuts, AICC round 1-2](https://www.kaggle.com/competitions/the-defected-nuts-aicc-round-1-2). Only photos of good nuts are given for training, and the model has to mark the damaged pixels on new photos.

## The task

- Train on 431 photos of normal nuts. There are no examples of defects.
- For each of 70 test photos, output a `1024 x 1024` `uint8` anomaly map.
- Metric: AUPRO, with one global threshold sweep, so scores must be comparable across images.
- The only allowed backbone is an ImageNet-pretrained ResNet-18.

## Method

PaDiM (Patch Distribution Modeling) on a frozen ResNet-18, with no training of the network:

1. Take features from `layer1`, `layer2` and `layer3` on a `28 x 28` grid (448 per patch) and keep a random 100.
2. Fit a Gaussian (mean and covariance) for each patch location over the normal photos.
3. Score test patches by Mahalanobis distance.
4. Upscale, blur, and scale to 0-255 with one global scale clipped at the 99.9th percentile.

## What is here

| File | Contents |
|---|---|
| [aicc-baseline-the-defected-nuts.ipynb](aicc-baseline-the-defected-nuts.ipynb) | The full solution: a simple mean-image baseline, then PaDiM and the submission |
| [kernel-metadata.json](kernel-metadata.json) | Kaggle kernel settings |

## How to run

Download the competition data from Kaggle into `data/train` and `data/test`, then:

```bash
pip install torch torchvision opencv-python pillow matplotlib pandas tqdm
jupyter notebook aicc-baseline-the-defected-nuts.ipynb
```

The last cell writes `submission.csv` (about 92 MB, git-ignored) with columns `id` and `data`, the map as base85-encoded bytes.

On Kaggle, attach the competition as a data source, change `data/train` and `data/test` to the paths under `/kaggle/input/`, run all cells and submit the output.

Team: the-defected-nuts. Kaggle: `prvsiyan`.

## Licence

Our own code is under the [MIT licence](LICENSE). The competition data is not included.

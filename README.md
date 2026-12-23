# nanoTabPFN Prior Lab

**Can a tiny tabular model learn what to do when a sensor glitches?** An experiment for [Prior Labs Advent of TabPFN, Day 22](https://platform.priorlabs.ai/advent/day/22).

Imagine calibrating a room occupancy detector with 32 labeled sensor readings. A flicker in the light sensor or a transient CO₂ reading can land in those calibration rows or happen later, when the detector is running. The 32 examples guide nanoTabPFN's predictions while its weights stay fixed. We test whether exposure to scattered measurement spikes during synthetic pretraining changes how it handles either case.

With spikes in both sets of readings, the outlier prior improved mean ROC AUC from **0.830 to 0.958** in the office and from **0.732 to 0.837** in the lab. Clipped logistic regression was stronger in the lab, and the course model scored higher on clean readings in both rooms.

[Watch the short narrated explainer](occupancy-walkthrough.mp4).

## One change to the prior

The [course baseline](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) generates two-column tables with a noisy straight line separating the two classes. Each batch gives nanoTabPFN the labels for some rows and asks it to predict the rest. The model learns how to use labeled examples by repeating that task on fresh tables.

The **outlier prior** takes the same tables and, after generating the labels, independently perturbs each feature cell with 8% probability. A perturbed value moves up or down by six standard deviations, measured on that feature's clean labeled context. A separate random generator for perturbations keeps the underlying tables and initial weights matched by seed.

**Hypothesis.** The outlier prior will improve held-out ROC AUC when a few bad measurements appear in labeled and unlabeled rows. Scattered extreme values model sporadic measurement failures. Clean data gives a check on the cost of this robustness.

Think of the prior as a supply of practice tables. Both models learn from the same underlying pattern, but the modified model also sees examples where a very large number is a bad reading and the label still follows the original pattern. Labeled rows matter twice because the model uses them to scale the features and as examples to attend to. A glitch there can affect many predictions.

Both runs use two attention blocks, 48-dimensional embeddings, four attention heads, 32 synthetic tables per batch, and 750 AdamW steps with a cosine learning-rate schedule starting at 0.001. The model and training loop reproduce the equations and settings of the course's *first, fast run*.

## Evaluation

As a baseline check, the seed-42 checkpoint scored 79.8% mean accuracy on the cookbook’s three fixed synthetic tasks. The cookbook reports 80.0%.

Four real binary tasks from [scikit-learn's bundled datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) use the same ten stratified splits per task. Each split supplies 32 labeled rows, with all remaining rows held out. The digits task treats the pixel values as tabular features. Columns with zero variance in the clean context are dropped in both conditions. Each corrupted table is reused across methods. Logistic regression uses the same labeled rows and serves as a conventional reference.

## Results

| Dataset | Course · clean | Outlier prior · clean | Course · spikes | Outlier prior · spikes | Δ spikes |
|:--|--:|--:|--:|--:|--:|
| Breast cancer | 0.544 | 0.583 | 0.445 | 0.372 | -0.073 |
| Iris 1 vs 2 | 0.982 | 0.951 | 0.805 | 0.949 | +0.144 |
| Wine 1 vs 2 | 0.869 | 0.813 | 0.647 | 0.752 | +0.104 |
| Digits 3 vs 8 | 0.642 | 0.570 | 0.552 | 0.553 | +0.001 |
| **Mean** | 0.759 | 0.729 | 0.612 | 0.656 | +0.044 |

Mean ROC AUC with injected spikes changed from **0.612** to **0.656** (+0.044). On clean data it changed from **0.759** to **0.729** (-0.030). The per-training-seed mean change on corrupted data ranged from -0.066 to +0.147. Logistic regression averaged 0.992 on clean data and 0.866 with injected spikes.

The benchmark averages the ten repeated context splits and all three training seeds. Each dataset contributes equally. The splits share rows, and the evaluation deliberately matches the training corruption. These numbers measure sensitivity to this specific injected error pattern on four datasets.

On an Apple M5 using its CPU, the six runs took 105.2 seconds of pretraining in total (16.6–18.6 seconds per checkpoint).

## Where the outlier prior helps

The follow-up reuses the six released checkpoints and the original splits. At the 8% spike rate, it applies the same injected values to the labeled context, the unlabeled queries, or both. It also doubles the rate in both partitions to 16% while keeping spike magnitude fixed.

As a preprocessing control, we clip features to Tukey fences fitted on the observed labeled rows (1.5 interquartile ranges below the first quartile and above the third). The same bounds apply to context and queries, and columns with zero interquartile range pass through as observed. We run this control with the course checkpoint and with logistic regression.

| Where spikes appear | Course | Outlier prior | Δ prior | Course + clipping | Logistic | Logistic + clipping |
|:--|--:|--:|--:|--:|--:|--:|
| Clean | 0.759 | 0.729 | -0.030 | 0.769 | 0.992 | 0.993 |
| Labeled context only, 8% | 0.637 | 0.683 | +0.046 | 0.689 | 0.970 | 0.981 |
| Unlabeled queries only, 8% | 0.716 | 0.624 | -0.091 | 0.738 | 0.904 | 0.948 |
| Both, 8% | 0.612 | 0.656 | +0.044 | 0.676 | 0.866 | 0.933 |
| Both, 16% | 0.529 | 0.619 | +0.090 | 0.579 | 0.766 | 0.846 |

These are mean ROC AUC scores over the four bundled tasks. With spikes only in queries, all three training seeds lost AUC on average. At 16% in both partitions, the outlier prior beat the clipped course model by 0.040 AUC, and clipped logistic regression scored highest in every condition. The single change to pretraining produced a measurable trade-off.

## Can it handle occupancy sensor glitches?

We added two independent UCI datasets with real environmental readings. The office dataset uses temperature, humidity, light and CO₂. The lab dataset uses temperature, light, sound level and CO₂, with any positive occupancy count treated as occupied. We use measured analog channels to make the spike intervention interpretable. [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N) · [UCI Room Occupancy Estimation](https://doi.org/10.24432/C5P605)

Each of ten calibration draws uses 16 occupied and 16 empty readings from the earlier period. In the office dataset, the official training file supplies calibration rows and the later `datatest2.txt` supplies queries. In the lab dataset, December supplies calibration rows and January supplies queries. Each dataset uses 1,024 evenly spaced readings from its later period, without selecting on query labels. The ten draws reuse that query set.

| Dataset | Where spikes appear | Course | Outlier prior | Δ prior | Course + clipping | Logistic | Logistic + clipping |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Office | Clean | 0.959 | 0.945 | -0.013 | 0.954 | 0.994 | 0.993 |
| Office | Context only, 8% | 0.918 | 0.978 | +0.060 | 0.922 | 0.973 | 0.968 |
| Office | Queries only, 8% | 0.902 | 0.917 | +0.015 | 0.909 | 0.876 | 0.907 |
| Office | Both, 8% | 0.830 | 0.958 | +0.127 | 0.843 | 0.867 | 0.877 |
| Office | Both, 16% | 0.711 | 0.924 | +0.213 | 0.741 | 0.758 | 0.797 |
| Lab | Clean | 0.920 | 0.866 | -0.054 | 0.868 | 0.999 | 1.000 |
| Lab | Context only, 8% | 0.987 | 0.937 | -0.050 | 0.988 | 0.988 | 0.995 |
| Lab | Queries only, 8% | 0.745 | 0.842 | +0.097 | 0.766 | 0.852 | 0.933 |
| Lab | Both, 8% | 0.732 | 0.837 | +0.105 | 0.852 | 0.822 | 0.920 |
| Lab | Both, 16% | 0.693 | 0.783 | +0.090 | 0.784 | 0.730 | 0.837 |

With spikes in both partitions, all three matched seed pairs improved in each room at both spike rates. The improvement in the office held against clipping and logistic regression. In the lab, clipped logistic regression won every condition. The sensor readings and occupancy labels come from real rooms, and the faults are injected stress tests. Scores are mean ROC AUC, and deltas use the unrounded means. Evaluating both rooms from the released checkpoints took 34 seconds on the Apple M5 CPU.

## Reproduce

From the repository root, use Python 3.12 and run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --device cpu --output reproduced
```

The runner uses CUDA or Apple Metal when available and falls back to CPU. Use `--device cpu` to force CPU. A short end-to-end check is `python experiment.py --steps 2 --seeds 99 --output smoke`.

Run `python robustness.py` to reproduce the follow-up on CPU using the released checkpoints. Use `--checkpoints reproduced` to evaluate weights from a fresh training run.

To rerun the occupancy benchmark, download the original UCI archives and pass their directory to the same runner.

```sh
mkdir -p .data
curl -fL 'https://archive.ics.uci.edu/static/public/357/occupancy%2Bdetection.zip' \
  -o .data/occupancy-detection.zip
curl -fL 'https://archive.ics.uci.edu/static/public/864/room%2Boccupancy%2Bestimation.zip' \
  -o .data/room-occupancy-estimation.zip
python robustness.py --occupancy-data .data
```

- [Per-split scores](results/scores.csv) include ROC AUC and accuracy.
- [Robustness scores](results/robustness.csv) include every follow-up condition, split, and checkpoint.
- [Occupancy scores](results/occupancy.csv) include every calibration draw and checkpoint on both sensor datasets.
- [Run metadata](results/run.json) records seeds, device, and elapsed pretraining time per checkpoint.
- [Course checkpoint](results/course-lines-42.pt) and [outlier checkpoint](results/outlier-lines-42.pt) are PyTorch state dictionaries. The results directory includes both checkpoints for seeds 42, 43, and 44.

Load a checkpoint with

```python
import torch
from experiment import NanoTabPFN

model = NanoTabPFN()
model.load_state_dict(torch.load("results/outlier-lines-42.pt", map_location="cpu", weights_only=True))
model.eval()
```

The model takes batched labeled features, binary labels, and unlabeled features, and returns two logits per unlabeled row. The [course notebook](https://github.com/PriorLabs/tabpfn-cookbook/blob/8443c3891eda61ab72691fdcc79c76a2e58a67bc/notebooks/pretrain_nanotabpfn_teaching.ipynb) and [nanoTabPFN](https://github.com/automl/nanoTabPFN) give the model's background.

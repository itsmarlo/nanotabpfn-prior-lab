# Can nanoTabPFN learn to handle a faulty sensor?

An empty office measures **21.00°C**. We inject an error into the thermometer reading, which now says **15.65°C**. The room is still empty. Can a model learn from practice examples where the measurement changes and the answer stays the same?

[Watch the narrated experiment with English captions](occupancy-walkthrough.mp4) · [Prior Labs Advent, Day 22](https://platform.priorlabs.ai/advent/day/22)

The example comes from the second labeled row of our first office split. The readings and occupancy labels are real. We simulated the faults so we could give every model exactly the same errors.

## What changed and why

The **prior** is the recipe that generates practice tables. The [course baseline](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) draws a new line for each table. Each row has two numbers, like the coordinates of a point. Its position above or below the line, with a little noise, determines its label.

On each table, nanoTabPFN gets some labeled rows (the **context**) and guesses the hidden labels of the other rows (the **queries**). Training updates the model after each batch of guesses. By the end, it has practiced on 24,000 tables. When we give it a real room's examples, the weights stay fixed.

**Our hypothesis** was that a model trained with occasional measurement errors would rank occupied readings above empty ones more reliably when both the examples and new readings contain spikes. We also tested clean data to measure the cost.

We changed one step in [the training loop](experiment.py). After generating the labels, we independently gave each feature value an 8% chance of moving up or down by six standard deviations. We measured the scale of each column using its clean labeled rows. This makes the size of a glitch relative to the sensor's usual variation, whether it measures degrees or parts per million.

| Office example | Temperature | Humidity | Light | CO₂ | Label |
|:--|--:|--:|--:|--:|:--|
| Recorded | 21.00°C | 24.36% | 0 lux | 443 ppm | Empty |
| With the injected spike | **15.65°C** | 24.36% | 0 lux | 443 ppm | Empty |

Why keep the label? A thermometer can give a false reading even when nobody enters or leaves the room. Keeping the original answer gives the model a reason to use the other measurements when one looks suspicious. The experiment measures whether predictions improve. It cannot tell us exactly which cues the model used.

## What happened in two real rooms?

We gave each model 32 earlier readings, half occupied and half empty, then scored 1,024 later readings per room. **ROC AUC** measures how often an occupied reading ranks above an empty one, with ties counting half. A score of 0.5 means chance ranking and 1.0 means perfect ranking.

| Room and condition | Course model | Outlier prior | Logistic regression with clipping |
|:--|--:|--:|--:|
| Office, clean | 0.959 | 0.945 | **0.993** |
| Office, spikes in both sets | 0.830 | **0.958** | 0.877 |
| Lab, clean | 0.920 | 0.866 | **1.000** |
| Lab, spikes in both sets | 0.732 | 0.837 | **0.920** |

At the 8% training spike rate, **all three matched training seeds improved in both rooms** when both sets contained spikes. On clean readings the course model beat the outlier prior in both rooms. In the lab, clipping extreme values before fitting logistic regression worked best across all five conditions.

## Does it help beyond those rooms?

We tested four more real datasets. With 8% spikes in both sets of rows, the largest gains came from iris and wine. Breast cancer lost 0.073 AUC with spikes, and digits barely changed. On average, the gain with spikes came with a 0.030 loss on clean data.

| Dataset | Course · clean | Outlier prior · clean | Course · spikes | Outlier prior · spikes | Δ spikes |
|:--|--:|--:|--:|--:|--:|
| Breast cancer | 0.544 | 0.583 | 0.445 | 0.372 | -0.073 |
| Iris 1 vs 2 | 0.982 | 0.951 | 0.805 | 0.949 | +0.144 |
| Wine 1 vs 2 | 0.869 | 0.813 | 0.647 | 0.752 | +0.104 |
| Digits 3 vs 8 | 0.642 | 0.570 | 0.552 | 0.553 | +0.001 |
| **Mean** | 0.759 | 0.729 | 0.612 | 0.656 | +0.044 |

Each of the four tasks contributes equally. The mean change with spikes ranged from −0.066 to +0.147 across training seeds. That spread makes the four-task average sensitive to initialization and the practice tables each seed generated.

### Why the location of a glitch matters

A bad **context** value can affect many predictions. The model uses those rows to calculate each column's mean and standard deviation and to look up labeled examples. A bad **query** value affects the row being scored. We tested the two cases separately, reusing the same spikes.

Across the four tasks, the outlier prior gained **0.046 AUC** when only the context had spikes. When only queries had spikes, it lost **0.091 AUC** and all three seeds declined on average. A clean calibration set followed by a faulty sensor is a different problem from faults throughout calibration and use.

<details>
<summary>All five conditions and preprocessing controls on the four bundled tasks</summary>

| Where spikes appear | Course | Outlier prior | Δ prior | Course + clipping | Logistic | Logistic + clipping |
|:--|--:|--:|--:|--:|--:|--:|
| Clean | 0.759 | 0.729 | -0.030 | 0.769 | 0.992 | 0.993 |
| Labeled context only, 8% | 0.637 | 0.683 | +0.046 | 0.689 | 0.970 | 0.981 |
| Unlabeled queries only, 8% | 0.716 | 0.624 | -0.091 | 0.738 | 0.904 | 0.948 |
| Both, 8% | 0.612 | 0.656 | +0.044 | 0.676 | 0.866 | 0.933 |
| Both, 16% | 0.529 | 0.619 | +0.090 | 0.579 | 0.766 | 0.846 |

</details>

<details>
<summary>All five conditions and preprocessing controls in the two rooms</summary>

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

</details>

## How we kept the comparison fair

- **Matched training.** We reproduced the course's first fast run with two attention blocks, 48-dimensional embeddings, four heads, 32 tables per batch and 750 AdamW steps. The learning rate starts at 0.001 and follows a cosine schedule. Both versions use seeds 42, 43 and 44. A separate random generator adds spikes so each pair starts with identical weights and underlying tables. The course model at seed 42 scored 79.8% mean accuracy on the three fixed synthetic tasks. The cookbook reports 80.0%.
- **Later readings from each room.** The office uses temperature, humidity, light and CO₂ from `datatraining.txt` and later `datatest2.txt`. The lab uses 13 temperature, light, sound and CO₂ channels from December for calibration and January for testing. Any positive count means occupied. We drew ten sets of 32 examples per room and reused the same 1,024 evenly spaced later rows. [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N) · [UCI Room Occupancy Estimation](https://doi.org/10.24432/C5P605)
- **Four other datasets.** Each task uses ten stratified splits with 32 labeled examples and all remaining rows for testing. Digit pixels serve as table columns. [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- **Identical inputs.** We dropped columns constant in the clean context and reused each corrupted table across methods. We also doubled the spike rate to 16% while keeping the spike size fixed. For the clipping controls, we estimated quartiles from the observed labeled rows and restricted both sets to 1.5 interquartile ranges beyond those quartiles. Columns with zero interquartile range passed through unchanged.
- **Scoring.** We averaged ROC AUC across ten splits and, for nanoTabPFN, three training seeds. Differences use unrounded scores. The splits share rows. The 8% test deliberately matches training, and even the 16% test uses the same spike shape. Sensor drift, outages and real failure rates remain open questions.

## Reproduce the experiment

On an Apple M5 CPU, training all six checkpoints took **105.2 seconds** in total (16.6–18.6 seconds each). Evaluating the two rooms from saved weights took another 34 seconds. A second CPU training run reproduced every saved parameter and all 560 original score rows exactly.

From the repository root, use Python 3.12 and run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --device cpu --output reproduced
```

The runner uses CUDA or Apple Metal when available and falls back to CPU. Use `--device cpu` to force CPU. A short end-to-end check is `python experiment.py --steps 2 --seeds 99 --output smoke`.

Run the four-task stress test with `python robustness.py --checkpoints reproduced --output reproduced/robustness.csv`. To use the six published checkpoints instead, omit `--checkpoints reproduced` in either evaluation command.

To rerun the occupancy benchmark, download the original UCI archives and pass their directory to the same runner.

```sh
mkdir -p .data
curl -fL 'https://archive.ics.uci.edu/static/public/357/occupancy%2Bdetection.zip' \
  -o .data/occupancy-detection.zip
curl -fL 'https://archive.ics.uci.edu/static/public/864/room%2Boccupancy%2Bestimation.zip' \
  -o .data/room-occupancy-estimation.zip
python robustness.py --occupancy-data .data --checkpoints reproduced --output reproduced/occupancy.csv
```

## Scores and trained weights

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

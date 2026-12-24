# Can nanoTabPFN learn to handle a faulty sensor?

An empty office measures **21.00°C**. We inject an error into the thermometer reading, which now says **15.65°C**. The room is still empty. Can a model learn from practice examples where the measurement changes and the answer stays the same?

[Watch the silent walkthrough (84 seconds, 1080p)](occupancy-walkthrough.mp4) · [All nine datasets](results/report.md) · [Trained weights](#scores-and-trained-weights) · [Prior Labs Advent, Day 22](https://platform.priorlabs.ai/advent/day/22)

**Hypothesis.** If the practice tables sometimes contain wrong measurements with correct labels, nanoTabPFN will rank occupied rooms more reliably when spikes affect both calibration and later readings.

**Result.** With 8% spikes in both sets, all three training seeds beat the course model in both rooms. Mean ROC AUC rose by **0.127 in the office** and **0.105 in the lab**. The advantage disappeared on clean data and varied when a sensor froze. Across nine datasets, simply clipping the course model’s inputs scored higher on average than changing the prior.

## What changed and why

The **prior** is the recipe that generates practice tables. The [course baseline](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) draws a new line for each table. Each row has two numbers, like the coordinates of a point. Its position above or below the line, with a little noise, determines its label.

On each table, nanoTabPFN gets some labeled rows (the **context**) and guesses the hidden labels of the other rows (the **queries**). Training updates the model after each batch of guesses. By the end, it has practiced on 24,000 tables. When we give it a real room's examples, the weights stay fixed.

Imagine Sprout sorting dots above and below a line. You color each dot according to its side, slide a few dots across the line without changing their colors, then hide some colors for Sprout to guess. Now a dot far from the others can be misleading. A model that trusts every extreme value can make a very confident mistake, which costs more during training than a cautious guess.

![A measurement error moves a blue dot below the line among orange squares. It keeps its original label.](prior.svg)

We changed one step in [the training loop](experiment.py). After generating the labels, we independently gave each feature value an 8% chance of moving up or down by six standard deviations. We measured the scale of each column using its clean labeled rows. This makes the size of a glitch relative to the sensor's usual variation, whether it measures degrees or parts per million.

| Office example | Temperature | Humidity | Light | CO₂ | Label |
|:--|--:|--:|--:|--:|:--|
| Recorded | 21.00°C | 24.36% | 0 lux | 443 ppm | Empty |
| With the injected spike | **15.65°C** | 24.36% | 0 lux | 443 ppm | Empty |

This is the second labeled row of the first office split. We simulated the spike. Why keep the label? A thermometer can give a false reading even when nobody enters or leaves the room. Keeping the original answer gives the model a reason to use the other measurements when one looks suspicious. The experiment measures whether predictions improve. It cannot tell us exactly which cues the model used.

## What happened in two real rooms?

We gave each model 32 earlier readings, half occupied and half empty, then scored 1,024 later readings per room. **ROC AUC** measures how often an occupied reading ranks above an empty one, with ties counting half. A score of 0.5 means chance ranking and 1.0 means perfect ranking.

| Room and condition | Course model | Outlier prior | Logistic regression with clipping |
|:--|--:|--:|--:|
| Office, clean | 0.959 | 0.945 | **0.993** |
| Office, spikes in both sets | 0.830 | **0.958** | 0.877 |
| Lab, clean | 0.920 | 0.866 | **1.000** |
| Lab, spikes in both sets | 0.732 | 0.837 | **0.920** |

At the 8% training spike rate, **all three matched training seeds improved in both rooms** when both sets contained spikes. On clean readings the course model beat the outlier prior in both rooms. In the lab, clipping extreme values before fitting logistic regression worked best across all five conditions.

## What if a sensor gets stuck?

We kept calibration clean and froze the CO₂ channel at its first later reading for all 1,024 queries. Every other measurement and label stayed unchanged. This failure never appeared in training.

| Room | Course | Outlier prior | Δ AUC | Course + clipping | Logistic + clipping |
|:--|--:|--:|--:|--:|--:|
| Office | 0.907 | 0.943 | +0.036 | 0.903 | 0.992 |
| Lab | 0.927 | 0.888 | −0.039 | 0.878 | 1.000 |

The average difference was **−0.002**. Only seed 44 improved in the office. A frozen sensor can report a perfectly ordinary value for hours. Our model sees rows without timestamps, so it has no direct way to check how long a reading has stayed the same.

## How far does the result travel?

We added seven binary tasks to the two rooms. For each dataset we compared the same checkpoints on the same rows, first clean and then with simulated spikes. Only the two room datasets test occupancy. The other seven test whether the effect carries over to different kinds of measurements.

| Dataset | Clean Δ AUC | Course with spikes | Outlier with spikes | Δ AUC with spikes |
|:--|--:|--:|--:|--:|
| Office | −0.013 | 0.830 | 0.958 | +0.127 |
| Lab | −0.054 | 0.732 | 0.837 | +0.105 |
| Breast cancer | +0.039 | 0.445 | 0.372 | −0.073 |
| Iris 1 vs 2 | −0.031 | 0.805 | 0.949 | +0.144 |
| Wine 1 vs 2 | −0.056 | 0.647 | 0.752 | +0.104 |
| Digits 3 vs 8 | −0.072 | 0.552 | 0.553 | +0.001 |
| Sonar | −0.038 | 0.603 | 0.606 | +0.003 |
| Ionosphere | −0.075 | 0.641 | 0.631 | −0.009 |
| Banknote | +0.058 | 0.488 | 0.519 | +0.031 |
| **Mean** | **−0.027** | **0.638** | **0.686** | **+0.048** |

Δ is outlier minus course, computed before rounding. Each dataset counts equally. The average change with spikes was **+0.110, −0.032 and +0.066** for seeds 42, 43 and 44. On breast cancer and banknote data the course model even ranked below chance with spikes. Three seeds leave considerable uncertainty.

### Would simpler preprocessing work?

| Location of spikes | Course | Outlier prior | Δ AUC | Course + clipping | Logistic | Logistic + clipping |
|:--|--:|--:|--:|--:|--:|--:|
| Clean | 0.771 | 0.744 | −0.027 | 0.770 | 0.956 | 0.956 |
| Context only, 8% | 0.711 | 0.732 | +0.020 | 0.739 | 0.917 | 0.932 |
| Queries only, 8% | 0.700 | 0.669 | −0.031 | 0.726 | 0.839 | 0.893 |
| Both, 8% | 0.638 | 0.686 | +0.048 | 0.699 | 0.804 | 0.868 |
| Both, 16% | 0.581 | 0.655 | +0.075 | 0.629 | 0.711 | 0.782 |

A bad context value can change every prediction because the model uses the labeled rows to normalize each column. A bad query value affects just that row. When spikes began only after calibration, the outlier prior lost 0.031 AUC on average.

For a new dataset I would try clipped logistic regression first. It led the nine-task average in every spike condition. The strongest case for changing the prior is narrower. In the office with spikes throughout, it beat even clipped logistic regression by 0.081 AUC.

[Inspect all five methods and paired seed differences](results/report.md)

## How we kept the comparison fair

- **Matched training.** We reproduced the course's first fast run with two attention blocks, 48-dimensional embeddings, four heads, 32 tables per batch and 750 AdamW steps. The learning rate starts at 0.001 and follows a cosine schedule. Both versions use seeds 42, 43 and 44. A separate random generator adds spikes so each pair starts with identical weights and underlying tables. The course model at seed 42 scored 79.8% mean accuracy on the three fixed synthetic tasks. The cookbook reports 80.0%.
- **Later readings from each room.** The office uses temperature, humidity, light and CO₂ from `datatraining.txt` and later `datatest2.txt`. The lab uses 13 temperature, light, sound and CO₂ channels from December for calibration and January for testing. Any positive count means occupied. We drew ten sets of 32 examples per room and reused the same 1,024 evenly spaced later rows. [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N) · [UCI Room Occupancy Estimation](https://doi.org/10.24432/C5P605)
- **Seven other datasets.** Each task uses ten stratified splits with 32 labeled examples and all remaining rows for testing. Four come from [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html), with digit pixels treated as columns. The three follow-up UCI tasks use every numeric input in [Sonar](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) (208 rows, M positive), [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) (351 rows, g positive) and [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) (1,372 rows, 1 positive). These are random row splits, so related observations may occur on both sides.
- **Identical inputs.** We dropped columns constant in the clean context and reused each corrupted table across methods. We also doubled the spike rate to 16% while keeping the spike size fixed. For the clipping controls, we estimated quartiles from the observed labeled rows and restricted both sets to 1.5 interquartile ranges beyond those quartiles. Columns with zero interquartile range passed through unchanged.
- **Scoring.** We averaged ROC AUC across ten splits and, for nanoTabPFN, three training seeds. Differences use unrounded scores. The splits share rows. The 8% test deliberately matches training, and even the 16% test uses the same spike shape. The CO₂ freeze is a separate simulation. We have no field measurements of fault rates.

## Reproduce the experiment

On an Apple M5 CPU, training all six checkpoints took **105.2 seconds** in total (16.6–18.6 seconds each). Evaluating the two rooms from saved weights took another 34 seconds. A repeat CPU run took **1 minute 57 seconds** including the initial evaluation. It reproduced every saved parameter and all 560 original score rows exactly. The additional robustness tests below run separately.

From the repository root, use Python 3.12 and run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --device cpu --output reproduced
```

By default the runner uses CUDA or Apple Metal when available and falls back to CPU. Use `--device cpu` to force CPU. A short end-to-end check is `python experiment.py --steps 2 --seeds 99 --output smoke`.

Run `python -m unittest` for offline checks of the corruption patterns and score files. To check the published numbers without installing PyTorch, run `python3 report.py` with Python 3.10 or newer. It checks every expected dataset, condition, split, model and seed before calculating the tables.

To rerun all evaluations, use the commands below. The download script checks SHA-256 hashes and reuses local files. The three extra UCI tasks took about 40 seconds on CPU and the freeze test took 8 seconds. To skip training, set `weights=results` and keep the output directory separate.

```sh
sh fetch-data.sh
weights=reproduced
mkdir -p reproduced
if [ "$weights" = results ]; then cp results/run.json reproduced/run.json; fi
python robustness.py --checkpoints "$weights" --output reproduced/robustness.csv
python robustness.py --occupancy-data .data --checkpoints "$weights" --output reproduced/occupancy.csv
python robustness.py --transfer-data .data --checkpoints "$weights" --output reproduced/transfer.csv
python robustness.py --freeze-data .data --checkpoints "$weights" --output reproduced/freeze.csv
python report.py reproduced > reproduced/report.md
diff -u results/report.md reproduced/report.md
```

## Scores and trained weights

- [Per-split scores](results/scores.csv) include ROC AUC and accuracy.
- [Robustness scores](results/robustness.csv) include every follow-up condition, split, and checkpoint.
- [Occupancy scores](results/occupancy.csv) include every calibration draw and checkpoint on both sensor datasets.
- [Transfer scores](results/transfer.csv) and [frozen CO₂ scores](results/freeze.csv) cover the follow-up tests.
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

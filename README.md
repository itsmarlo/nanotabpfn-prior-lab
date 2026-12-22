# nanoTabPFN Prior Lab

**Can a tiny tabular model learn to handle bad measurements from the synthetic tables it sees during pretraining?** An experiment for [Prior Labs Advent of TabPFN, Day 22](https://platform.priorlabs.ai/advent/day/22).

## One change to the prior

The [course baseline](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) generates two-column tables with a noisy straight line separating the two classes. Each batch gives nanoTabPFN the labels for some rows and asks it to predict the rest. The model learns how to use labeled examples by repeating that task on fresh tables.

The **outlier prior** takes the same tables and, after generating the labels, independently perturbs each feature cell with 8% probability. A perturbed value moves up or down by six standard deviations, measured on that feature's clean labeled context. A separate random generator for perturbations keeps the underlying tables and initial weights matched by seed.

**Hypothesis.** The outlier prior will improve held-out ROC AUC when a few bad measurements appear in labeled and unlabeled rows. Scattered extreme values model sporadic measurement failures. Clean data gives a check on the cost of this robustness.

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

[Watch the narrated walkthrough](walkthrough.mp4).

## Reproduce

From the repository root, use Python 3.12 and run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --output reproduced
```

The runner uses CUDA or Apple Metal when available and falls back to CPU. Use `--device cpu` to force CPU. A short end-to-end check is `python experiment.py --steps 2 --seeds 99 --output smoke`.

- [Per-split scores](results/scores.csv) include ROC AUC and accuracy.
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

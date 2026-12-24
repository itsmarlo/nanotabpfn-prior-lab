"""Reproduce the Prior Labs teaching baseline and test a sparse-outlier prior."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


OUTLIER_RATE = 0.08
OUTLIER_SCALE = 6.0
CONTEXT_SIZE = 32
SPLITS = 10
PRIORS = ("course-lines", "outlier-lines")


class TableBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.feature_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.row_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))
        self.feature_norm = nn.LayerNorm(width)
        self.row_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, cells, context_size):
        batch, rows, columns, width = cells.shape
        within_rows = cells.reshape(batch * rows, columns, width)
        update, _ = self.feature_attention(within_rows, within_rows, within_rows)
        within_rows = self.feature_norm(within_rows + update)
        within_columns = within_rows.reshape(batch, rows, columns, width)
        within_columns = within_columns.transpose(1, 2).reshape(batch * columns, rows, width)
        labeled = within_columns[:, :context_size]
        update, _ = self.row_attention(within_columns, labeled, labeled)
        within_columns = self.row_norm(within_columns + update)
        cells = within_columns.reshape(batch, columns, rows, width).transpose(1, 2)
        return self.output_norm(cells + self.mlp(cells))


class NanoTabPFN(nn.Module):
    def __init__(self):
        super().__init__()
        width = 48
        self.feature_encoder = nn.Linear(1, width)
        self.label_encoder = nn.Linear(1, width)
        self.blocks = nn.ModuleList(TableBlock(width) for _ in range(2))
        self.decoder = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                     nn.Linear(4 * width, 2))

    def forward(self, context_x, context_y, query_x):
        context_size = context_x.shape[1]
        features = torch.cat((context_x, query_x), dim=1)
        features = (features - context_x.mean(1, keepdim=True)) / (
            context_x.std(1, keepdim=True) + 1e-8
        )
        labels = F.pad(2 * context_y - 1, (0, query_x.shape[1]))
        cells = torch.cat((self.feature_encoder(features.unsqueeze(-1)),
                           self.label_encoder(labels[:, :, None, None])), dim=2)
        for block in self.blocks:
            cells = block(cells, context_size)
        return self.decoder(cells[:, context_size:, -1])


def line_tables():
    """The cookbook's line prior, including its draw order and context range."""
    intercept = torch.randn(32, 1)
    slope = torch.randn(32, 1)
    first = torch.randn(32, 50)
    boundary = intercept + slope * first
    second = boundary + torch.randn(32, 50)
    labels = (second + 0.1 * torch.randn(32, 50) > boundary).float()
    context_size = torch.randint(10, 48, ()).item()
    return torch.stack((first, second), dim=-1), labels, context_size


def corrupt(features, reference, rng, *, rate=OUTLIER_RATE):
    """Add sparse signed spikes in units of each clean context column's SD."""
    selected = rng.random(features.shape) < rate
    signs = np.where(rng.random(features.shape) < 0.5, -1.0, 1.0)
    scales = reference.std(axis=-2, ddof=1, keepdims=True)
    return (features + selected * signs * OUTLIER_SCALE * scales).astype(
        features.dtype
    )


def train(prior, seed, steps, device):
    torch.manual_seed(seed)
    spikes = np.random.default_rng(seed)
    model = NanoTabPFN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        x, y, context_size = line_tables()
        if prior == "outlier-lines":
            x = torch.from_numpy(corrupt(x.numpy(), x[:, :context_size].numpy(), spikes))
        x, y = x.to(device), y.to(device)
        logits = model(x[:, :context_size], y[:, :context_size], x[:, context_size:])
        loss = F.cross_entropy(logits.reshape(-1, 2), y[:, context_size:].reshape(-1).long())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % max(steps // 5, 1) == 0 or step == steps:
            print(f"{prior} seed {seed} step {step}/{steps} loss {loss.item():.4f}", flush=True)
    return model.cpu().eval(), round(time.perf_counter() - start, 2)


def real_datasets():
    specs = (
        ("Breast cancer", load_breast_cancer, (0, 1)),
        ("Iris 1 vs 2", load_iris, (1, 2)),
        ("Wine 1 vs 2", load_wine, (1, 2)),
        ("Digits 3 vs 8", load_digits, (3, 8)),
    )
    for name, load, classes in specs:
        x, y = load(return_X_y=True)
        selected = np.isin(y, classes)
        yield name, x[selected].astype(np.float32), (y[selected] == classes[1]).astype(int)


@torch.inference_mode()
def predict(model, context_x, context_y, query_x):
    x = torch.from_numpy(context_x)[None]
    y = torch.as_tensor(context_y, dtype=torch.float32)[None]
    return np.concatenate([
        model(x, y, query[None]).softmax(-1)[0, :, 1].numpy()
        for query in torch.from_numpy(query_x).split(64)
    ])


def score(dataset, condition, split, prior, seed, labels, probabilities):
    return {
        "dataset": dataset,
        "condition": condition,
        "split": split,
        "model": prior,
        "seed": seed,
        "roc_auc": roc_auc_score(labels, probabilities),
        "accuracy": accuracy_score(labels, probabilities >= 0.5),
    }


def real_splits(datasets=None):
    for dataset, x, y in (real_datasets() if datasets is None else datasets):
        splitter = StratifiedShuffleSplit(n_splits=SPLITS, train_size=CONTEXT_SIZE,
                                         random_state=2201)
        for split, (context, query) in enumerate(splitter.split(x, y), start=1):
            # A context-constant column has no reliable scale.
            active = np.ptp(x[context], axis=0) > 0
            yield dataset, split, x[context][:, active], y[context], x[query][:, active], y[query]


def logistic_probabilities(context_x, context_y, query_x):
    logreg = make_pipeline(StandardScaler(), LogisticRegression())
    logreg.fit(context_x, context_y)
    return logreg.predict_proba(query_x)[:, 1]


def evaluate(models):
    for dataset, split, clean_context, context_y, clean_query, query_y in real_splits():
        corrupted = corrupt(np.concatenate((clean_context, clean_query)), clean_context,
                            np.random.default_rng(5500 + split))
        conditions = (
            ("clean", clean_context, clean_query),
            ("outliers", corrupted[:CONTEXT_SIZE], corrupted[CONTEXT_SIZE:]),
        )
        for condition, context_x, query_x in conditions:
            yield score(dataset, condition, split, "logistic", "", query_y,
                        logistic_probabilities(context_x, context_y, query_x))
            for (prior, seed), model in models.items():
                yield score(dataset, condition, split, prior, seed, query_y,
                            predict(model, context_x, context_y, query_x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")

    torch.set_num_threads(2)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    args.output.mkdir(parents=True, exist_ok=True)
    models = {}
    timings = []
    for seed in args.seeds:
        for prior in PRIORS:
            model, seconds = train(prior, seed, args.steps, device)
            models[prior, seed] = model
            torch.save(model.state_dict(), args.output / f"{prior}-{seed}.pt")
            timings.append({"model": prior, "seed": seed, "seconds": seconds})
            print(f"Finished {prior} seed {seed} in {seconds:.2f}s", flush=True)

    scores = list(evaluate(models))
    with (args.output / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    metadata = {
        "device": device,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "steps": args.steps,
        "seeds": args.seeds,
        "timings": timings,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(scores)} score rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()

"""Stress-test released nanoTabPFN checkpoints without retraining."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from experiment import (
    CONTEXT_SIZE,
    OUTLIER_RATE,
    PRIORS,
    SPLITS,
    NanoTabPFN,
    corrupt,
    logistic_probabilities,
    predict,
    real_splits,
    score,
)


def read_rows(archive, member, fields, target):
    with zipfile.ZipFile(archive) as source, source.open(member) as file:
        # The office dataset has an unlabeled leading row-index column.
        rows = csv.reader(io.TextIOWrapper(file, encoding="utf-8-sig"))
        columns = next(rows)
        first_row = next(rows)
        if len(first_row) == len(columns) + 1 and columns[0] == "date":
            columns.insert(0, "row_index")
        records = [dict(zip(columns, first_row, strict=True))]
        records.extend(dict(zip(columns, row, strict=True)) for row in rows if row)
    sensor_values = np.array([[float(row[field]) for field in fields] for row in records],
                             dtype=np.float32)
    occupied = np.array([int(row[target]) > 0 for row in records], dtype=int)
    dates = [row.get("Date", row.get("date")) for row in records]
    return sensor_values, occupied, dates


def occupancy_splits(directory):
    office = directory / "occupancy-detection.zip"
    office_fields = ("Temperature", "Humidity", "Light", "CO2")
    office_context, office_y, _ = read_rows(office, "datatraining.txt", office_fields, "Occupancy")
    office_query, office_query_y, _ = read_rows(office, "datatest2.txt", office_fields, "Occupancy")

    lab_fields = tuple(f"S{node}_{sensor}" for sensor in ("Temp", "Light", "Sound")
                       for node in range(1, 5)) + ("S5_CO2",)
    lab, lab_y, dates = read_rows(directory / "room-occupancy-estimation.zip",
                                 "Occupancy_Estimation.csv", lab_fields, "Room_Occupancy_Count")
    december = np.array([date.startswith("2017/12/") for date in dates])
    datasets = (
        ("Office occupancy", office_context, office_y, office_query, office_query_y),
        ("Lab occupancy", lab[december], lab_y[december], lab[~december], lab_y[~december]),
    )
    for dataset, context_pool, context_labels, query_pool, query_labels in datasets:
        query = np.linspace(0, len(query_pool) - 1, num=1024, dtype=int)
        by_class = [np.flatnonzero(context_labels == label) for label in (0, 1)]
        for split in range(1, SPLITS + 1):
            rng = np.random.default_rng(2201 + split)
            context = rng.permutation(np.concatenate([
                rng.choice(rows, CONTEXT_SIZE // 2, replace=False) for rows in by_class
            ]))
            active = np.ptp(context_pool[context], axis=0) > 0
            if not active[-1]:
                raise ValueError("CO2 is constant in the calibration sample")
            yield (dataset, split, context_pool[context][:, active], context_labels[context],
                   query_pool[query][:, active], query_labels[query])


def transfer_datasets(directory):
    for name, filename, positive in (
        ("Sonar", "sonar.all-data", "M"),
        ("Ionosphere", "ionosphere.data", "g"),
        ("Banknote", "banknote.txt", "1"),
    ):
        with (directory / filename).open(newline="") as file:
            rows = list(csv.reader(file))
        x = np.asarray([row[:-1] for row in rows], dtype=np.float32)
        y = np.asarray([row[-1] == positive for row in rows], dtype=int)
        yield name, x, y


def frozen_co2(context, query, split):
    """Both room schemas put CO2 last. Hold its first later reading."""
    frozen = query.copy()
    frozen[:, -1] = query[0, -1]
    yield "frozen-co2", context, frozen


def load_checkpoints(directory):
    models = {}
    metadata = json.loads((directory / "run.json").read_text())
    for seed in metadata["seeds"]:
        for prior in PRIORS:
            model = NanoTabPFN()
            weights = torch.load(
                directory / f"{prior}-{seed}.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(weights)
            models[prior, seed] = model.eval()
    return models


def stress_conditions(context, query, split):
    joined = np.concatenate((context, query))
    # Reuse the original corruption draws. At double the rate, the extra spikes
    # are added on top of the original set, with the same signs and magnitude.
    sparse = corrupt(joined, context, np.random.default_rng(5500 + split))
    dense = corrupt(joined, context, np.random.default_rng(5500 + split),
                    rate=2 * OUTLIER_RATE)
    size = len(context)
    yield "clean", context, query
    yield "context-only", sparse[:size], query
    yield "query-only", context, sparse[size:]
    yield "both", sparse[:size], sparse[size:]
    yield "both-double-rate", dense[:size], dense[size:]


def clip_to_context(context, query):
    """Clip both partitions to Tukey fences fitted on the observed context."""
    lower_quartile, upper_quartile = np.quantile(context, [0.25, 0.75], axis=0)
    spread = 1.5 * (upper_quartile - lower_quartile)
    # A zero IQR leaves no meaningful clipping interval, even if the feature
    # varies outside the central half of the labeled rows.
    lower = np.where(spread > 0, lower_quartile - spread, -np.inf).astype(context.dtype)
    upper = np.where(spread > 0, upper_quartile + spread, np.inf).astype(context.dtype)
    return np.clip(context, lower, upper), np.clip(query, lower, upper)


def evaluate_robustness(models, splits, conditions=stress_conditions):
    for dataset, split, context, context_y, query, query_y in splits:
        for condition, context_x, query_x in conditions(context, query, split):
            clipped_context, clipped_query = clip_to_context(context_x, query_x)
            yield score(dataset, condition, split, "logistic", "", query_y,
                        logistic_probabilities(context_x, context_y, query_x))
            yield score(dataset, condition, split, "logistic-clipped", "", query_y,
                        logistic_probabilities(clipped_context, context_y, clipped_query))
            for (prior, seed), model in models.items():
                yield score(dataset, condition, split, prior, seed, query_y,
                            predict(model, context_x, context_y, query_x))
                if prior == "course-lines":
                    yield score(dataset, condition, split, "course-lines-clipped", seed,
                                query_y, predict(model, clipped_context, context_y, clipped_query))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("results"))
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--transfer-data", type=Path, help="directory with three UCI text files")
    data.add_argument("--freeze-data", type=Path, help="room archives for CO2 freeze test")
    data.add_argument("--occupancy-data", type=Path, help="directory with the two UCI archives")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    models = load_checkpoints(args.checkpoints)
    conditions = stress_conditions
    if args.transfer_data:
        splits = real_splits(transfer_datasets(args.transfer_data))
        output = args.output or Path("results/transfer.csv")
    elif args.freeze_data:
        splits = occupancy_splits(args.freeze_data)
        conditions = frozen_co2
        output = args.output or Path("results/freeze.csv")
    elif args.occupancy_data is None:
        splits = real_splits()
        output = args.output or Path("results/robustness.csv")
    else:
        splits = occupancy_splits(args.occupancy_data)
        output = args.output or Path("results/occupancy.csv")
    scores = list(evaluate_robustness(models, splits, conditions))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    print(f"Wrote {len(scores)} score rows to {output}")


if __name__ == "__main__":
    main()

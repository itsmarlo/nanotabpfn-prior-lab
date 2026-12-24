"""Validate the complete comparison and print Markdown. Only needs Python."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOMS = ("Office occupancy", "Lab occupancy")
TASKS = ROOMS + ("Breast cancer", "Iris 1 vs 2", "Wine 1 vs 2", "Digits 3 vs 8",
                 "Sonar", "Ionosphere", "Banknote")
CONDITIONS = ("clean", "context-only", "query-only", "both", "both-double-rate")
MODELS = ("course-lines", "outlier-lines", "course-lines-clipped", "logistic", "logistic-clipped")


def read_scores(directory, seeds):
    scores = {}
    for filename, tasks, conditions in (
        ("occupancy", ROOMS, CONDITIONS),
        ("robustness", TASKS[2:6], CONDITIONS),
        ("transfer", TASKS[6:], CONDITIONS),
        ("freeze", ROOMS, ("frozen-co2",)),
    ):
        expected = {(task, condition, split, model, seed)
                    for task in tasks for condition in conditions for split in range(1, 11)
                    for model in MODELS for seed in ([""] if model.startswith("logistic") else seeds)}
        with (directory / f"{filename}.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                key = (row["dataset"], row["condition"], int(row["split"]), row["model"], row["seed"])
                auc = float(row["roc_auc"])
                if key not in expected or not 0 <= auc <= 1:
                    raise ValueError(f"{filename}: duplicate, unexpected or invalid score {key}")
                expected.remove(key)
                scores[key] = auc
        if expected:
            raise ValueError(f"{filename}: missing {len(expected)} scores, including {next(iter(expected))}")
    return scores


def report(directory):
    seeds = [str(seed) for seed in json.loads((directory / "run.json").read_text())["seeds"]]
    scores = read_scores(directory, seeds)
    print("# Paired ROC AUC on real tables\n")
    print("Each seed column shows outlier minus course over ten matched splits. "
          "The mean row weights datasets equally. Splits reuse rows, so these are descriptive results. "
          "Clipping uses only the labeled context to set limits.\n")
    for condition in (*CONDITIONS, "frozen-co2"):
        tasks = ROOMS if condition == "frozen-co2" else TASKS
        print(f"## {condition}\n")
        print("| Dataset | Course | Outlier | Course clipped | Logistic | Logistic clipped | Δ | "
              + " | ".join(f"Δ {s}" for s in seeds) + " |")
        print("|:--|" + "--:|" * (6 + len(seeds)))
        rows = []
        for task in tasks:
            by_seed = [[mean(scores[task, condition, split, model, seed] for split in range(1, 11))
                        for seed in ([""] if model.startswith("logistic") else seeds)]
                       for model in MODELS]
            deltas = [b - a for a, b in zip(*by_seed[:2], strict=True)]
            rows.append([*map(mean, by_seed), mean(deltas), *deltas])
        rows.append(list(map(mean, zip(*rows, strict=True))))
        for task, row in zip((*tasks, "**Mean**"), rows, strict=True):
            values = [f"{v:.3f}" if i < 5 else f"{v:+.3f}" for i, v in enumerate(row)]
            print(f"| {task} | " + " | ".join(values) + " |")
        if condition != "frozen-co2":
            print()


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))

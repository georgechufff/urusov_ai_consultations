"""Compare generation scores on the same items using a stratified paired bootstrap."""

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles


METRICS = ("faithfulness", "factual_correctness_f1")


def load_rows(path):
    return {
        row["id"]: row for row in map(json.loads, path.read_bytes().splitlines())
    }


def score(row, metric):
    value = row.get("scores", {}).get(metric)
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def compare(left, right, samples, metric):
    by_category = defaultdict(list)
    for sample_id, sample in samples.items():
        first = score(left.get(sample_id, {}), metric)
        second = score(right.get(sample_id, {}), metric)
        if first is not None and second is not None:
            by_category[sample["category"]].append(first - second)
    differences = list(itertools.chain.from_iterable(by_category.values()))
    if not differences:
        return {"paired_n": 0, "mean_difference": None, "ci95": None}

    interval = None
    if len(differences) >= 2:
        rng = random.Random(42)
        draws = [
            sum(sum(rng.choices(group, k=len(group))) for group in by_category.values()) / len(differences)
            for _ in range(10_000)
        ]
        percentiles = quantiles(draws, n=1000, method="inclusive")
        interval = [percentiles[24], percentiles[974]]
    return {"paired_n": len(differences), "mean_difference": mean(differences), "ci95": interval}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path, nargs="+", help="One directory containing results.jsonl per candidate")
    args = parser.parse_args()
    samples = load_rows(args.dataset)
    models = {}
    for directory in args.results:
        settings = json.loads((directory / "settings.json").read_bytes())
        model = settings["model"]
        if model in models:
            parser.error(f"Duplicate model: {model}")
        models[model] = load_rows(directory / "results.jsonl")

    summary = {}
    for name, rows in models.items():
        summary[name] = {}
        for metric in METRICS:
            values = [score(rows.get(sample_id, {}), metric) for sample_id in samples]
            valid = [value for value in values if value is not None]
            summary[name][metric] = {"n": len(valid), "mean": mean(valid) if valid else None}

    pairs = [
        {"left": left, "right": right, **{
            metric: compare(models[left], models[right], samples, metric) for metric in METRICS
        }}
        for left, right in itertools.combinations(models, 2)
    ]
    print(json.dumps({"requested_per_model": len(samples), "models": summary, "paired": pairs}, indent=2))


if __name__ == "__main__":
    main()

import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / "evaluation"
runs = root / "runs"


def rows(path):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    indexed = {item["id"]: item for item in data}
    if len(data) != len(indexed) and path.parent.name != "judge":
        raise ValueError(f"Duplicate IDs in {path}")
    return indexed


def report(sample, directory, size):
    expected = rows(sample)
    results = rows(directory / "results.jsonl")
    if len(expected) != size or expected.keys() != results.keys():
        raise ValueError(directory)
    for key, row in results.items():
        if row["category"] != expected[key]["category"]:
            raise ValueError(key)
    metrics = list(next(iter(results.values()))["scores"])
    print(directory.parent.name, directory.name, *metrics)
    categories = sorted({r["category"] for r in results.values()}) if size == 500 else []
    for category in ["all", *categories]:
        group = [r for r in results.values() if category in ("all", r["category"])]
        values = []
        for metric in metrics:
            scores = [r["scores"][metric] for r in group if r["scores"].get(metric) is not None]
            if not all(0 <= x <= 1 for x in scores) or (size == 500 and len(scores) != size and category == "all"):
                raise ValueError(metric)
            values.append(f"{mean(scores):.4f} ({len(scores)}, zeros={scores.count(0)})")
        print(category, *values)


if __name__ == "__main__":
    for task in ("retrieval", "generation"):
        path = runs / "rerun-20261208-215439" / task
        dataset = root / f"{task}.jsonl"
        settings = json.loads((path / "settings.json").read_bytes())
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != settings["dataset_sha256"]:
            raise ValueError(dataset)
        report(dataset, path, 500)
    ranking = runs / "ranking-100-seed42"
    for method in ("rrf", "bm25", "tfidf", "bge-m3"):
        report(ranking / "sample.jsonl", ranking / method, 100)
    generation = runs / "generation-models-seed42"
    for model in ("gemini", "nano", "qwen4", "qwen15"):
        report(generation / "sample.jsonl", generation / model / "judge", 100)


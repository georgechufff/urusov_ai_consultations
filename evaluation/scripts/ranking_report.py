import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


METHODS = {
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "bge-m3": "BGE-M3",
    "rosberta": "ru-en-RoSBERTa",
    "e5-ru-law": "multilingual-e5-small-ru-law",
    "gemini": "Gemini Embedding 001 (OpenRouter)",
    "rrf": "RRF (BM25 + BGE-M3)",
}


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def describe(values):
    return {"median": statistics.median(values), "p95": statistics.quantiles(values, n=100, method="inclusive")[94]}


def paired_intervals(sample, scores, baseline):
    groups = defaultdict(list)
    for row in sample:
        groups[row["category"]].append(row["id"])
    rng = random.Random(42)
    intervals = {}
    for metric in ("context_recall", "context_precision"):
        deltas = [
            [
                scores[key][metric] - baseline[key][metric] for key in keys
                if scores[key].get(metric) is not None and baseline[key].get(metric) is not None
            ]
            for keys in groups.values()
        ]
        n = sum(map(len, deltas))
        if not n:
            continue
        distribution = [
            sum(sum(rng.choices(group, k=len(group))) for group in deltas if group) / n
            for _ in range(5000)
        ]
        quantiles = statistics.quantiles(distribution, n=1000, method="inclusive")
        low, high = quantiles[24], quantiles[974]
        intervals[metric] = {"n": n, "difference": sum(map(sum, deltas)) / n, "ci95": [low, high]}
    return intervals


def main(path):
    sample = read(path / "sample.jsonl")
    expected = {row["id"] for row in sample}
    base = json.loads((path / "base-manifest.json").read_bytes())
    extra = {}
    for name in ("rosberta", "e5-ru-law", "gemini"):
        manifest_path = path / f"{name}-manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_bytes())
            if (base["collection"], base["num_chunks"]) != (manifest["collection"], manifest["num_chunks"]):
                raise ValueError("Base and additional methods used different chunks")
            extra.update(manifest)
    report = {
        "sample_size": len(sample),
        "categories": dict(Counter(row["category"] for row in sample)),
        "preparation": {**base, **extra},
        "methods": {},
    }
    comparable = {}
    lines = [
        "# Сравнение алгоритмов ранжирования",
        "",
        f"Одна стратифицированная выборка из {len(sample)} запросов, топ-{base['k']}, {base['num_chunks']} чанков.",
        f"Коллекция Qdrant: `{base['collection']}`.",
        "",
        "| Метод | Context Recall | Context Precision | Ранжирование p50 / p95, мс | Запрос целиком p50 / p95, мс |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in METHODS.items():
        source, per_query = path / f"{method}.jsonl", path / method / "results.jsonl"
        if not source.exists():
            continue
        rows = read(source)
        if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
            continue
        latency = {metric: describe([row[metric] for row in rows]) for metric in ("query_ms", "ranking_ms", "total_ms")}
        scores = {}
        if per_query.exists():
            values_by_id = {key: {} for key in expected}
            for row in read(per_query):
                values_by_id[row["id"]].update({
                    key: value for key, value in row["scores"].items() if value is not None
                })
            comparable[method] = values_by_id
            for metric in ("context_recall", "context_precision"):
                values = [row[metric] for row in values_by_id.values() if metric in row]
                scores[metric] = {"mean": statistics.mean(values) if values else None, "n": len(values)}
        report["methods"][method] = {"latency": latency, "scores": scores}
        values = []
        for metric in ("context_recall", "context_precision"):
            score = scores.get(metric)
            if not score or score["mean"] is None:
                values.append("—")
            else:
                coverage = f" ({score['n']}/{len(sample)})" if score["n"] != len(sample) else ""
                values.append(f"{score['mean']:.3f}{coverage}")
        timings = [f"{latency[metric]['median']:.2f} / {latency[metric]['p95']:.2f}" for metric in ("ranking_ms", "total_ms")]
        lines.append("| " + " | ".join([label, *values, *timings]) + " |")
    if "rrf" in comparable:
        report["paired_difference_vs_rrf"] = {
            method: paired_intervals(sample, scores, comparable["rrf"])
            for method, scores in comparable.items() if method != "rrf"
        }
    lines.extend([
        "",
        "Ранжирование включает поиск по уже подготовленной репрезентации запроса, чтение топ‑4 и RRF-слияние для гибрида.",
        "Задержка запроса целиком дополнительно включает токенизацию или вычисление эмбеддинга. "
        "Метрики качества рассчитывает Ragas с OpenRouter GPT‑4.1 mini. Задержка судьи исключена из замера.",
        "",
        "JSON-отчёт дополнительно содержит парные разницы относительно RRF с 95%-ми интервалами "
        "стратифицированного бутстрапа по запросам. Прикладной срез представлен тремя запросами.",
    ])
    (path / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (path / "comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)

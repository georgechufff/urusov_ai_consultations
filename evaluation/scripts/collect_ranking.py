import argparse
import json
import random
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]


def select(seed):
    groups = defaultdict(list)
    for line in (HERE / "retrieval.jsonl").read_bytes().splitlines():
        sample = json.loads(line)
        groups[sample["category"]].append(sample)
    rng = random.Random(seed)
    quotas = {group: len(rows) * 100 // 500 for group, rows in groups.items()}
    remainder = sorted(groups, key=lambda group: (-(len(groups[group]) * 100 % 500), group))
    for group in remainder[:100 - sum(quotas.values())]:
        quotas[group] += 1
    selected = [row for group in sorted(groups) for row in rng.sample(groups[group], quotas[group])]
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("base", "extra"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--context", default="desktop-linux")
    parser.add_argument("--container", default="urusov_ai_consultations-urusov-1")
    parser.add_argument("--embed-url", default="http://urusov-ranking-rosberta:8000/v1")
    parser.add_argument("--model", default="ai-forever/ru-en-RoSBERTa")
    parser.add_argument("--method", choices=("rosberta", "e5-ru-law", "gemini"), default="rosberta")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.output / "sample.jsonl"
    rows = select(args.seed)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    if dataset.exists() and dataset.read_bytes() != data:
        raise ValueError("The output folder already has another sample")
    dataset.write_bytes(data)
    request = {
        "mode": args.mode, "embed_url": args.embed_url, "model": args.model, "method": args.method,
        "samples": [{"id": row["id"], "user_input": row["user_input"]} for row in rows],
    }
    base_manifest = args.output / "base-manifest.json"
    if args.mode == "extra":
        request["collection"] = json.loads(base_manifest.read_bytes())["collection"]
    code = Path(__file__).with_name("ranking_backend.py").read_text(encoding="utf-8")
    command = [args.docker, "--context", args.context, "exec", "-i", args.container, "python", "-u", "-c", code]
    counts = defaultdict(int)
    with ExitStack() as stack:
        proc = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        proc.stdin.write(json.dumps(request).encode())
        proc.stdin.close()
        outputs = {}
        for line in proc.stdout:
            row = json.loads(line)
            if "manifest" in row:
                manifest_name = "base" if args.mode == "base" else args.method
                manifest = args.output / f"{manifest_name}-manifest.json"
                manifest.write_text(json.dumps(row["manifest"], indent=2), encoding="utf-8")
                continue
            method = row["method"]
            if method not in outputs:
                outputs[method] = stack.enter_context((args.output / f"{method}.jsonl").open("w", encoding="utf-8", newline="\n"))
            outputs[method].write(json.dumps(row, ensure_ascii=False) + "\n")
            outputs[method].flush()
            counts[method] += 1
            if counts[method] % 25 == 0:
                print(f"{method}: {counts[method]}/{len(rows)}", flush=True)
        if proc.wait() != 0:
            raise RuntimeError(f"Docker collector exited with status {proc.returncode}")
    if len(counts) != (4 if args.mode == "base" else 1) or any(count != len(rows) for count in counts.values()):
        raise ValueError(f"Incomplete rankings: {dict(counts)}")


if __name__ == "__main__":
    main()

import argparse
import json
import subprocess
from pathlib import Path


CODE = """
import json
import sys
from urusov.configs import Config
from urusov.retrieval import HybridRetriever

config = Config()
retriever = HybridRetriever(config)
aliases = config.qdrant.get_aliases().aliases
collection = next((a.collection_name for a in aliases if a.alias_name == config.index_alias), config.index_alias)
for line in sys.stdin:
    sample = json.loads(line)
    try:
        hits = retriever.retrieve(sample["user_input"])
        contexts = [hit["metadata"] + "\\n" + hit["page_content"] for hit in hits]
        row = {"id": sample["id"], "collection": collection, "retrieved_contexts": contexts}
    except Exception as error:
        row = {"id": sample["id"], "error": type(error).__name__}
    print(json.dumps(row), flush=True)
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("docker", type=Path)
    parser.add_argument("container")
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", default="desktop-linux")
    args = parser.parse_args()
    dataset = Path(__file__).resolve().parents[1] / "retrieval.jsonl"
    samples = [json.loads(line) for line in dataset.read_bytes().splitlines()]
    command = [
        str(args.docker), "--context", args.context, "exec", "-i", args.container,
        "python", "-W", "ignore", "-c", CODE,
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for start in range(0, len(samples), 25):
            inputs = "".join(json.dumps(sample) + "\n" for sample in samples[start:start + 25])
            result = subprocess.run(command, input=inputs, text=True, capture_output=True, check=True)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            if any("error" in row for row in rows):
                raise RuntimeError(f"Retrieval errors: {[(r['id'], r['error']) for r in rows if 'error' in r]}")
            if [row["id"] for row in rows] != [row["id"] for row in samples[start:start + 25]]:
                raise RuntimeError("Container results did not match input IDs")
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"Retrieved {start + len(rows)}/{len(samples)}", flush=True)


if __name__ == "__main__":
    main()

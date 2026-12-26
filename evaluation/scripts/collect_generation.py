import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from urusov.configs import Config
from urusov.prompts import Prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parents[1] / "generation.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--request-options", type=json.loads, default={})
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if not isinstance(args.request_options, dict) or {"model", "messages"} & args.request_options.keys():
        parser.error("--request-options must be an object without model or messages")
    prompts = Prompts()
    config = Config()
    if not config.base_url or not config.api_key:
        parser.error("Configure BASE_URL and API_KEY.")
    model = config.main_model
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
    samples = [
        json.loads(line) for line in args.dataset.read_bytes().splitlines()
    ]
    if args.limit:
        samples = samples[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = set()
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            row = json.loads(line)
            if row["model"] != model or row.get("request_options", {}) != args.request_options:
                parser.error("Output already contains results with different generation settings")
            if row.get("response"):
                previous.add(row["id"])

    def collect(sample):
        passages = [
            {"id": number, "source": label, "text": content}
            for number, (label, content) in enumerate(
                (context.split("\n", 1) for context in sample["generation_contexts"]), 1
            )
        ]
        messages = prompts.legal_messages(sample["user_input"], None, passages, [])
        payload = {"model": model, "messages": messages, **args.request_options}
        request = Request(url, json.dumps(payload).encode(), headers)
        result = {"id": sample["id"], "model": model}
        if args.request_options:
            result["request_options"] = args.request_options
        for attempt in range(3):
            try:
                with urlopen(request, timeout=75) as response:
                    completion = json.load(response)
                choice = completion["choices"][0]
                answer = choice["message"]["content"]
                if completion.get("usage"):
                    result["usage"] = completion["usage"]
                result["finish_reason"] = choice.get("finish_reason")
                if answer and answer.strip():
                    return {**result, "response": answer.strip()}
                return {**result, "error": "Empty response"}
            except HTTPError as error:
                reason = f"HTTP {error.code}"
                if error.code not in (429, 500, 502, 503, 504):
                    return {**result, "error": reason}
            except (TimeoutError, URLError, RemoteDisconnected) as error:
                reason = type(error).__name__
            time.sleep(2 ** attempt)
        return {**result, "error": reason}

    pending = [sample for sample in samples if sample["id"] not in previous]
    with args.output.open("a", encoding="utf-8", newline="\n") as output:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(pending), args.workers):
                rows = list(pool.map(collect, pending[start:start + args.workers]))
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(f"Generated {start + len(rows)}/{len(pending)}", flush=True)
                if all("error" in row for row in rows):
                    print("Batch failed:", {row["error"] for row in rows}, flush=True)
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

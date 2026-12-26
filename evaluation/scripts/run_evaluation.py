import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
from openai import AsyncOpenAI, OpenAIError
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness, FactualCorrectness

from urusov.configs import Config
from urusov.prompts import Prompts


HERE = Path(__file__).resolve().parents[1]


async def run(args):
    config = Config()
    masked_names = sorted(set(args.mask_model_name), key=lambda name: (-len(name), name))
    model_name_pattern = (
        re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, masked_names)) + r")(?![\w-])", re.IGNORECASE)
        if masked_names else None
    )
    scorer_model = args.judge or os.getenv("EVAL_JUDGE_MODEL") or config.main_model
    judge_url = os.getenv("EVAL_JUDGE_BASE_URL")
    judge_key = os.getenv("EVAL_JUDGE_API_KEY") or config.api_key
    if not (judge_url or config.base_url) or not judge_key:
        raise ValueError("Configure BASE_URL and API_KEY or EVAL_JUDGE_BASE_URL and EVAL_JUDGE_API_KEY.")
    async with AsyncExitStack() as stack:
        judge_client_options = {}
        if args.usage_output:
            args.usage_output.parent.mkdir(parents=True, exist_ok=True)
            usage_file = stack.enter_context(args.usage_output.open("a", encoding="utf-8", newline="\n"))

            async def record_usage(response):
                if response.is_success and response.request.url.path.endswith("/chat/completions"):
                    await response.aread()
                    try:
                        usage = response.json().get("usage")
                    except ValueError:
                        return
                    if usage:
                        usage_file.write(json.dumps(usage) + "\n")
                        usage_file.flush()

            judge_client_options["http_client"] = await stack.enter_async_context(
                httpx.AsyncClient(event_hooks={"response": [record_usage]}, timeout=90)
            )
        judge_client = await stack.enter_async_context(
            AsyncOpenAI(base_url=judge_url or config.base_url, api_key=judge_key, timeout=90, **judge_client_options)
        )
        judge_options = {"max_tokens": 4096} if args.task == "generation" else {}
        judge = llm_factory(scorer_model, client=judge_client, **judge_options)
        if args.task == "generation":
            scorers = {
                "faithfulness": Faithfulness(llm=judge),
                "factual_correctness_f1": FactualCorrectness(llm=judge, mode="f1"),
            }
            prompts = Prompts()
            responses = {}
            if args.responses:
                for line in args.responses.read_bytes().splitlines():
                    row = json.loads(line)
                    if row.get("response"):
                        if row["model"] != config.main_model:
                            raise ValueError("Recorded generation model differs from MAIN_MODEL")
                        responses[row["id"]] = row["response"]
        else:
            scorers = {"context_recall": ContextRecall(llm=judge), "context_precision": ContextPrecision(llm=judge)}
            if args.retrieved:
                retrieved = {
                    row["id"]: row
                    for row in map(json.loads, args.retrieved.read_text(encoding="utf-8").splitlines())
                }
                collections = {row["collection"] for row in retrieved.values()}
                if len(collections) != 1:
                    raise ValueError("Expected results from one Qdrant collection")
                collection = collections.pop()
            else:
                from urusov.retrieval import HybridRetriever

                retriever = HybridRetriever(config)
                if not config.qdrant.collection_exists(config.index_alias):
                    raise RuntimeError(f"Qdrant alias missing: {config.index_alias}")
                collection = config.index_alias
                config.encode_dense(["Проверка сервера эмбеддингов"])

        dataset = (args.dataset or HERE / f"{args.task}.jsonl").read_bytes()
        samples = [json.loads(line) for line in dataset.splitlines()]
        if args.limit:
            samples = samples[:args.limit]
        if args.require_saved_responses:
            missing = sum(sample["id"] not in responses for sample in samples)
            if missing:
                raise ValueError(f"Missing {missing} saved generation responses")
        settings = {
            "task": args.task,
            "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
            "judge_model": scorer_model,
            "model": config.main_model if args.task == "generation" else config.dense_model,
            "index": collection if args.task == "retrieval" else None,
        }
        if judge_options:
            settings["judge_options"] = judge_options
        if masked_names:
            settings["masked_model_names"] = masked_names
        if judge_url:
            settings["judge_base_url"] = judge_url
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = args.output / "settings.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Output directory contains results from another configuration")
        manifest.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
        results_path = args.output / "results.jsonl"
        previous = {}
        if results_path.exists():
            for line in results_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                existing_scores = previous.get(row["id"], {}).get("scores", {})
                row["scores"] = {**existing_scores, **row["scores"]}
                previous[row["id"]] = row

        async def evaluate(sample):
            question, reference = sample["user_input"], sample["reference"]
            row = {
                "id": sample["id"],
                "category": sample["category"],
                "scores": previous.get(sample["id"], {}).get("scores", {}).copy(),
            }
            try:
                if args.task == "generation":
                    contexts = sample["generation_contexts"]
                    passages = []
                    for number, context in enumerate(contexts, 1):
                        label, text = context.split("\n", 1)
                        passages.append({"id": number, "source": label, "text": text})
                    response = responses.get(row["id"]) or previous.get(row["id"], {}).get("response")
                    if not response:
                        completion = await client.chat.completions.create(
                            model=config.main_model,
                            messages=prompts.legal_messages(question, None, passages, []),
                        )
                        response = (completion.choices[0].message.content or "").strip()
                    if not response:
                        raise ValueError("Empty model response")
                    row["response"] = response
                    judged_response = (
                        model_name_pattern.sub("[название модели]", response) if model_name_pattern else response
                    )
                    inputs = {
                        "faithfulness": dict(user_input=question, response=judged_response, retrieved_contexts=contexts),
                        "factual_correctness_f1": dict(response=judged_response, reference=reference),
                    }
                else:
                    if args.retrieved:
                        contexts = retrieved[row["id"]]["retrieved_contexts"]
                    else:
                        hits = await asyncio.to_thread(retriever.retrieve, question)
                        contexts = [f"{hit['metadata']}\n{hit['page_content']}" for hit in hits]
                    row["retrieved_contexts"] = contexts
                    if not contexts:
                        row["scores"] = dict.fromkeys(scorers, 0.0)
                        return row
                    inputs = dict.fromkeys(
                        scorers, dict(user_input=question, reference=reference, retrieved_contexts=contexts)
                    )
                async def score(name, scorer):
                    try:
                        value = float((await scorer.ascore(**inputs[name])).value)
                        row["scores"][name] = value if math.isfinite(value) else None
                    except Exception as error:
                        row.setdefault("errors", {})[name] = error_label(error)

                await asyncio.gather(*(
                    score(name, scorer) for name, scorer in scorers.items() if row["scores"].get(name) is None
                ))
            except Exception as error:
                row["errors"] = {"system": error_label(error)}
            return row

        pending = [
            sample for sample in samples
            if sample["id"] not in previous or previous[sample["id"]].get("errors")
        ]
        if args.task == "generation" and any(
            not responses.get(sample["id"]) and not previous.get(sample["id"], {}).get("response")
            for sample in pending
        ):
            if not config.base_url or not config.api_key:
                raise ValueError("Configure BASE_URL and API_KEY to generate missing answers.")
            client = await stack.enter_async_context(
                AsyncOpenAI(base_url=config.base_url, api_key=config.api_key, timeout=90)
            )
        with results_path.open("a", encoding="utf-8", newline="\n") as output:
            for start in range(0, len(pending), args.concurrency):
                batch = await asyncio.gather(*(evaluate(row) for row in pending[start:start + args.concurrency]))
                for row in batch:
                    previous[row["id"]] = row
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                if start == 0 or (start + len(batch)) % 25 == 0 or start + len(batch) == len(pending):
                    print(f"{args.task}: {start + len(batch)}/{len(pending)} processed", flush=True)
                if start == 0 and all(row.get("errors") and not row["scores"] for row in batch):
                    break
                if any(
                    label.endswith(("HTTP 401)", "HTTP 402)"))
                    for row in batch
                    for label in row.get("errors", {}).values()
                ):
                    print("Provider authorization or credit error. Progress saved.", flush=True)
                    break

        selected = [previous[row["id"]] for row in samples if row["id"] in previous]
        categories = defaultdict(list)
        for row in selected:
            categories[row["category"]].append(row)
        summary = {
            "requested": len(samples),
            "processed": len(selected),
            "scores": summarize(selected, scorers),
            "by_category": {name: summarize(rows, scorers) for name, rows in categories.items()},
            "errors": {},
        }
        for row in selected:
            for name, error in row.get("errors", {}).items():
                key = f"{name}: {error}"
                summary["errors"][key] = summary["errors"].get(key, 0) + 1
        summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
        (args.output / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
        print(summary_text)
        return int(any(score["n"] != len(samples) for score in summary["scores"].values()))


def summarize(rows, scorers):
    result = {}
    for name in scorers:
        values = [row["scores"][name] for row in rows if row["scores"].get(name) is not None]
        result[name] = {"n": len(values), "mean": sum(values) / len(values) if values else None}
    return result


def error_label(error):
    cause = error
    while cause and not isinstance(cause, OpenAIError):
        cause = cause.__cause__
    status = getattr(cause, "status_code", None)
    return f"{type(error).__name__} (HTTP {status})" if status else type(error).__name__


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("generation", "retrieval"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge")
    parser.add_argument("--mask-model-name", action="append", default=[], metavar="NAME")
    parser.add_argument("--usage-output", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--retrieved", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--require-saved-responses", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 0 or args.concurrency < 1:
        parser.error("limit must be nonnegative and concurrency must be positive")
    if any(not name.strip() for name in args.mask_model_name):
        parser.error("--mask-model-name must be nonempty")
    if args.require_saved_responses and (args.task != "generation" or not args.responses):
        parser.error("--require-saved-responses requires generation and --responses")
    if (args.retrieved and args.task != "retrieval") or (args.responses and args.task != "generation"):
        parser.error("--retrieved is for retrieval and --responses is for generation")
    raise SystemExit(asyncio.run(run(args)))

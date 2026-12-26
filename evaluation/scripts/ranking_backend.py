import hashlib
import heapq
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from qdrant_client import models

from urusov.configs import Config
from urusov.retrieval import HybridRetriever


def tokens(text):
    return re.findall(r"\w+", text.lower())


class Tfidf:
    def __init__(self, documents):
        counts = [Counter(tokens(doc["page_content"])) for doc in documents]
        df = Counter(word for count in counts for word in count)
        self.idf = {word: math.log((1 + len(counts)) / (1 + freq)) + 1 for word, freq in df.items()}
        self.index = defaultdict(list)
        for pos, count in enumerate(counts):
            for word, weight in self.weights(count):
                self.index[word].append((pos, weight))
        self.documents = documents

    def weights(self, counts):
        values = [(word, (1 + math.log(count)) * self.idf[word]) for word, count in counts.items() if word in self.idf]
        norm = math.sqrt(sum(weight * weight for _, weight in values))
        return [(word, weight / norm) for word, weight in values]

    def prepare(self, question):
        return self.weights(Counter(tokens(question)))

    def rank(self, weights, limit):
        scores = defaultdict(float)
        for word, weight in weights:
            for pos, doc_weight in self.index[word]:
                scores[pos] += doc_weight * weight
        best = heapq.nlargest(limit, scores, key=lambda pos: (scores[pos], -pos))
        return [self.documents[pos] for pos in best]


def scroll(qdrant, collection, *, with_payload=True):
    points, offset = [], None
    while True:
        batch, offset = qdrant.scroll(
            collection_name=collection, offset=offset, limit=256, with_payload=with_payload
        )
        points.extend(batch)
        if offset is None:
            return points


def extra_index(qdrant, collection, points, embed, model, method, document_prefix, workers):
    fingerprint = hashlib.sha256(f"{collection}:{model}:{document_prefix}:v1".encode()).hexdigest()[:20]
    name = f"ranking_{method}_{fingerprint}"
    initialized = qdrant.collection_exists(name)
    existing = {point.id for point in scroll(qdrant, name, with_payload=False)} if initialized else set()
    pending = [point for point in points if point.id not in existing]
    if not pending and len(existing) == len(points):
        return name, True
    def encode(batch):
        return embed([document_prefix + point.payload["page_content"] for point in batch])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for window in range(0, len(pending), workers * 64):
            batches = [
                pending[start:start + 64]
                for start in range(window, min(window + workers * 64, len(pending)), 64)
            ]
            for index, (batch, vectors) in enumerate(zip(batches, pool.map(encode, batches), strict=True)):
                if not initialized:
                    qdrant.create_collection(name, vectors_config=models.VectorParams(
                        size=len(vectors[0]), distance=models.Distance.COSINE
                    ))
                    initialized = True
                qdrant.upsert(name, [
                    models.PointStruct(id=point.id, payload=point.payload, vector=vector)
                    for point, vector in zip(batch, vectors, strict=True)
                ], wait=True)
                start = window + index * 64
                if start % 1024 == 0:
                    print(f"{method}: {len(existing) + start + len(batch)}/{len(points)} chunks", file=sys.stderr, flush=True)
    if qdrant.count(name, exact=True).count != len(points):
        raise RuntimeError("Additional embedding index has an unexpected number of points")
    return name, False


def run(request):
    config = Config()
    retriever = HybridRetriever(config)
    qdrant = config.qdrant
    alias = config.index_alias
    collection = request.get("collection") or next(
        (item.collection_name for item in qdrant.get_aliases().aliases if item.alias_name == alias), alias
    )
    points = scroll(qdrant, collection)
    if not points:
        raise ValueError("The collection has no indexed chunks")
    methods = {}

    def search(query, using=None, prefetch=None, index=collection):
        result = qdrant.query_points(
            collection_name=index, query=query, using=using, prefetch=prefetch,
            limit=config.source_limit, with_payload=["metadata", "page_content"],
        )
        return [point.payload for point in result.points]

    def dense(question):
        return config.encode_dense([question])[0]

    def sparse(question):
        return retriever.sparse_vector(next(config.sparse_encoder.query_embed(question)))

    def fuse(vectors):
        dense_vector, sparse_vector = vectors
        prefetch = [models.Prefetch(query=dense_vector, using=retriever.dense_field, limit=config.candidate_limit)]
        if sparse_vector.indices:
            prefetch.append(models.Prefetch(query=sparse_vector, using=retriever.sparse_field, limit=config.candidate_limit))
        return search(models.FusionQuery(fusion=models.Fusion.RRF), prefetch=prefetch)

    started = time.perf_counter()
    if request["mode"] == "base":
        tfidf = Tfidf([point.payload for point in points])
        preparation = {"tfidf_seconds": time.perf_counter() - started}
        methods = {
            "bm25": (sparse, lambda query: search(query, retriever.sparse_field) if query.indices else []),
            "tfidf": (tfidf.prepare, lambda query: tfidf.rank(query, config.source_limit)),
            "bge-m3": (dense, lambda query: search(query, retriever.dense_field)),
            "rrf": (lambda question: (dense(question), sparse(question)), fuse),
        }
    else:
        model = request["model"]
        method = request.get("method") or "rosberta"
        prefixes = {"e5-ru-law": ("query: ", "passage: "), "rosberta": ("search_query: ", "search_document: "), "gemini": ("", "")}
        query_prefix, document_prefix = prefixes[method]
        remote = method == "gemini"
        client = OpenAI(
            base_url=config.base_url if remote else request["embed_url"],
            api_key=config.api_key if remote else "urusov-benchmark",
            timeout=120,
        )

        def embed(texts, is_query=False):
            input_type = "search_query" if is_query else "search_document"
            options = (
                {"dimensions": 768, "extra_body": {"input_type": input_type}}
                if remote else {"extra_body": {"truncate_prompt_tokens": 511}}
            )
            response = client.embeddings.create(model=model, input=texts, **options)
            return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

        index, reused = extra_index(qdrant, collection, points, embed, model, method, document_prefix, 10 if remote else 1)
        preparation = {f"{method}_seconds": time.perf_counter() - started, f"{method}_reused": reused, f"{method}_collection": index}
        methods = {method: (lambda question: embed([query_prefix + question], is_query=True)[0], lambda query: search(query, index=index))}

    manifest = {"collection": collection, "num_chunks": len(points), "k": config.source_limit, **preparation}
    print(json.dumps({"manifest": manifest}), flush=True)
    warmups = ["Что такое исковая давность?", "Как регулируется общее имущество?", "Куда подавать заявление?"]
    for prepare, rank in methods.values():
        for question in warmups:
            rank(prepare(question))

    for sample in request["samples"]:
        for method, (prepare, rank) in methods.items():
            start = time.perf_counter_ns()
            query = prepare(sample["user_input"])
            prepared = time.perf_counter_ns()
            hits = rank(query)
            finish = time.perf_counter_ns()
            result = {
                "id": sample["id"], "method": method, "collection": collection,
                "retrieved_contexts": [hit["metadata"] + "\n" + hit["page_content"] for hit in hits],
                "query_ms": (prepared - start) / 1e6,
                "ranking_ms": (finish - prepared) / 1e6,
                "total_ms": (finish - start) / 1e6,
            }
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run(json.load(sys.stdin))

import csv
from itertools import islice
from pathlib import Path
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import models

from ..configs import Config
from ..retrieval import HybridRetriever


class IndexBuilder:
    def __init__(self, config: Config):
        self.config = config
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
        )

    def read_chunks(self, source, name):
        reader = csv.DictReader(source)
        if not {"content", "metadata"}.issubset(reader.fieldnames or []):
            raise ValueError("The corpus CSV must contain content and metadata columns.")
        for row in reader:
            content = (row["content"] or "").strip()
            metadata = (row["metadata"] or "").strip() or f"{name}, row {reader.line_num}"
            for chunk in self.splitter.split_text(content):
                yield {"page_content": chunk, "metadata": metadata}

    def build(self, path: Path) -> int:
        config = self.config
        # The CSV module defaults to 128 KiB per field, which can truncate indexing of long laws.
        csv.field_size_limit(max(csv.field_size_limit(), 32 * 1024 * 1024))
        collection = f"{config.index_alias}_{uuid4().hex}"
        with path.open(encoding="utf-8-sig", newline="") as source:
            chunks = self.read_chunks(source, path.name)
            batch = list(islice(chunks, config.batch_size))
            if not batch:
                raise ValueError("The corpus contains no text to index.")

            texts = [payload["page_content"] for payload in batch]
            dense_vectors = config.encode_dense(texts)
            if len(dense_vectors) != len(batch):
                raise ValueError(
                    "The dense embedding service returned an unexpected number of vectors."
                )
            dimension = len(dense_vectors[0]) if dense_vectors else 0
            if not dimension:
                raise ValueError("The dense embedding service returned empty vectors.")
            sparse = config.sparse_encoder
            client = config.qdrant
            if not client.create_collection(
                collection_name=collection,
                vectors_config={
                    HybridRetriever.dense_field: models.VectorParams(
                        size=dimension, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    HybridRetriever.sparse_field: models.SparseVectorParams(
                        modifier=config.sparse_modifier
                    )
                },
            ):
                raise RuntimeError(f"Could not create {collection}.")

            count = 0
            try:
                while batch:
                    texts = [payload["page_content"] for payload in batch]
                    points = [
                        models.PointStruct(
                            id=count + offset,
                            vector={
                                HybridRetriever.dense_field: vector,
                                HybridRetriever.sparse_field: HybridRetriever.sparse_vector(terms),
                            },
                            payload=payload,
                        )
                        for offset, (payload, vector, terms) in enumerate(
                            zip(batch, dense_vectors, sparse.embed(texts), strict=True)
                        )
                    ]
                    result = client.upsert(collection_name=collection, points=points, wait=True)
                    if result.status != models.UpdateStatus.COMPLETED:
                        raise RuntimeError(
                            f"Indexing batch at offset {count} failed: {result.status}"
                        )
                    count += len(points)
                    batch = list(islice(chunks, config.batch_size))
                    if batch:
                        texts = [payload["page_content"] for payload in batch]
                        dense_vectors = config.encode_dense(texts)
            except Exception:
                client.delete_collection(collection)
                raise

        self.publish(collection)
        return count

    def publish(self, collection: str):
        client = self.config.qdrant
        name = self.config.index_alias
        actions = []
        if any(alias.alias_name == name for alias in client.get_aliases().aliases):
            actions.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=name))
            )
        actions.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=collection, alias_name=name)
            )
        )
        # Publication may have succeeded if the response times out. Retain the collection.
        if not client.update_collection_aliases(change_aliases_operations=actions):
            raise RuntimeError(f"Could not publish {collection} as {name}.")

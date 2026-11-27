from qdrant_client import models

from .configs import Config


class IndexUnavailable(RuntimeError):
    pass


class HybridRetriever:
    dense_field = "dense"
    sparse_field = "sparse"

    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def sparse_vector(embedding) -> models.SparseVector:
        return models.SparseVector(
            indices=embedding.indices.tolist(),
            values=embedding.values.tolist(),
        )

    def retrieve(self, query: str) -> list[dict]:
        config = self.config
        if not config.qdrant.collection_exists(config.index_alias):
            raise IndexUnavailable(
                "Индекс недоступен. Создайте его командой python -m urusov.db_creating."
            )

        dense = config.encode_dense(query, query=True).tolist()
        sparse = self.sparse_vector(next(config.sparse_encoder.query_embed(query)))
        prefetch = [
            models.Prefetch(query=dense, using=self.dense_field, limit=config.candidate_limit)
        ]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(query=sparse, using=self.sparse_field, limit=config.candidate_limit)
            )
        result = config.qdrant.query_points(
            collection_name=config.index_alias,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=config.source_limit,
            with_payload=["page_content", "metadata"],
        )
        return [point.payload for point in result.points if point.payload]

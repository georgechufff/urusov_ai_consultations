import hashlib
import os
from functools import cached_property
from pathlib import Path

from dotenv import load_dotenv


class Config:
    app_dir = Path(__file__).resolve().parent
    corpus_path = app_dir / "db_creating" / "all_legal_documents.csv"
    chunk_size = 1200
    chunk_overlap = 150
    batch_size = 25
    candidate_limit = 20
    source_limit = 4
    attachment_chars = 16000
    question_chars = 4000
    history_turns = 4

    def __init__(self):
        load_dotenv(self.app_dir.parent / ".env")
        self.model_id = "urusov"
        self.main_model = os.getenv("MAIN_MODEL", "openai/gpt-4o-mini")
        self.dense_model = os.getenv("DENSE_MODEL", "BAAI/bge-m3")
        self.sparse_model = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
        self.bm25_language = os.getenv("BM25_LANGUAGE", "russian")
        self.dense_device = os.getenv("DENSE_DEVICE") or None
        self.dense_query_prompt = os.getenv("DENSE_QUERY_PROMPT") or None
        self.dense_document_prompt = os.getenv("DENSE_DOCUMENT_PROMPT") or None
        self.base_url = os.getenv("BASE_URL")
        self.api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.qdrant_path = os.getenv("QDRANT_PATH")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY") or None
        self.collection = os.getenv("QDRANT_COLLECTION", "urusov_hybrid")

    @property
    def index_alias(self):
        settings = (
            1,
            self.dense_model,
            self.dense_document_prompt,
            self.sparse_model,
            self.bm25_language,
            self.chunk_size,
            self.chunk_overlap,
        )
        key = hashlib.sha256(repr(settings).encode()).hexdigest()[:16]
        return f"{self.collection}_{key}"

    @cached_property
    def dense_encoder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.dense_model, device=self.dense_device)

    def encode_dense(self, texts, *, query: bool = False):
        prompt = self.dense_query_prompt if query else self.dense_document_prompt
        return self.dense_encoder.encode(texts, normalize_embeddings=True, prompt_name=prompt)

    @cached_property
    def sparse_encoder(self):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=self.sparse_model, language=self.bm25_language)

    @cached_property
    def sparse_modifier(self):
        from fastembed import SparseTextEmbedding

        for model in SparseTextEmbedding.list_supported_models():
            if model["model"].casefold() == self.sparse_model.casefold():
                return "idf" if model.get("requires_idf") else None
        raise ValueError(f"Unsupported FastEmbed sparse model: {self.sparse_model}")

    @cached_property
    def qdrant(self):
        from qdrant_client import QdrantClient

        if self.qdrant_path:
            path = Path(self.qdrant_path).expanduser()
            return QdrantClient(path=str(self.app_dir.parent / path))
        return QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)

    @cached_property
    def chat_client(self):
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError("Set API_KEY to use the chat model.")
        return OpenAI(base_url=self.base_url, api_key=self.api_key)

    def complete(self, messages, model: str) -> str:
        response = self.chat_client.chat.completions.create(model=model, messages=messages)
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise RuntimeError(f"{model} returned no text.")
        return answer.strip()

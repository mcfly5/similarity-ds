"""Dense (Infinity, OpenAI-compatible API) and BM25 (fastembed) embeddings.

Records and queries must be embedded the same way; changing the model or the
BM25 language requires re-indexing the collection.
"""

from config import Configuration
from fastembed import SparseTextEmbedding
from openai import Client, DefaultHttpxClient
from qdrant_client import models

BM25_MODEL = "Qdrant/BM25"
BM25_MODEL_PATH = "models"


class Embedder:
    def __init__(
        self,
        conf: Configuration,
        client: Client | None = None,
        bm25: SparseTextEmbedding | None = None,
        batch_size: int = 32,
    ) -> None:
        self.conf = conf
        self.batch_size = batch_size
        self.client = client or Client(
            base_url=conf.emb_base_url,
            # The openai SDK requires a key; Infinity ignores it unless started with --api-key.
            api_key=conf.emb_api_key or "EMPTY",
            timeout=conf.emb_timeout,
            http_client=DefaultHttpxClient(verify=conf.emb_verify_ssl),
        )
        self.bm25 = bm25 or SparseTextEmbedding(
            BM25_MODEL, specific_model_path=BM25_MODEL_PATH, language=conf.bm25_language
        )

    def dense(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            # The SDK requests base64 by default; ask for plain floats explicitly.
            data = self.client.embeddings.create(
                input=texts[start : start + self.batch_size],
                model=self.conf.embedder_name,
                encoding_format="float",
            ).data
            vectors.extend(item.embedding for item in sorted(data, key=lambda d: d.index))
        return vectors

    def dense_size(self) -> int:
        return len(self.dense(["test"])[0])

    def sparse_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [_to_sparse(e) for e in self.bm25.embed(texts)]

    def sparse_query(self, text: str) -> models.SparseVector:
        return _to_sparse(next(iter(self.bm25.query_embed(text))))


def _to_sparse(embedding) -> models.SparseVector:
    return models.SparseVector(
        indices=embedding.indices.tolist(), values=embedding.values.tolist()
    )

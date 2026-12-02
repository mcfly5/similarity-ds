"""Qdrant collection of records: one point per record, point id = record_id."""

from config import Configuration
from loguru import logger
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

DENSE_VECTOR = "emb"
SPARSE_VECTOR = "bm25"
TEXT_FIELD = "text"
UPSERT_BATCH_SIZE = 32


def get_qdrant_client(conf: Configuration) -> QdrantClient:
    return QdrantClient(
        url=conf.qdrant_url,
        port=443,
        https=True,
        verify=conf.qdrant_verify_ssl,
        timeout=conf.qdrant_timeout,
    )


class RecordStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def ensure_collection(self, dense_size: int) -> None:
        """Create the collection if it's missing; fail if it exists with another dense size."""
        if not self.client.collection_exists(self.collection):
            logger.info(f"Create collection '{self.collection}', dense size {dense_size}")
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=dense_size, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            return
        info = self.client.get_collection(self.collection)
        existing = info.config.params.vectors[DENSE_VECTOR].size
        if existing != dense_size:
            raise RuntimeError(
                f"Collection '{self.collection}' has dense size {existing}, "
                f"the embedder returns {dense_size}. Re-index into another collection."
            )

    def upsert(
        self,
        ids: list[int],
        texts: list[str],
        dense: list[list[float]],
        sparse: list[models.SparseVector],
    ) -> None:
        if not len(ids) == len(texts) == len(dense) == len(sparse):
            raise ValueError(
                f"Count mismatch: {len(ids)} ids, {len(texts)} texts, "
                f"{len(dense)} dense, {len(sparse)} sparse"
            )
        points = [
            models.PointStruct(
                id=record_id,
                vector={DENSE_VECTOR: d, SPARSE_VECTOR: s},
                payload={TEXT_FIELD: text},
            )
            for record_id, text, d, s in zip(ids, texts, dense, sparse)
        ]
        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            self._upsert_batch(points[start : start + UPSERT_BATCH_SIZE])

    def _upsert_batch(self, points: list[models.PointStruct]) -> None:
        # A proxy in front of Qdrant may limit the body size; split until it fits.
        try:
            self.client.upsert(collection_name=self.collection, points=points)
        except UnexpectedResponse as err:
            if err.status_code != 413 or len(points) == 1:
                raise
            logger.warning(f"Batch of {len(points)} points is too large, splitting")
            half = len(points) // 2
            self._upsert_batch(points[:half])
            self._upsert_batch(points[half:])

    def delete(self, record_id: int) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=[record_id]),
        )

    def search_dense(self, dense: list[float], limit: int) -> list[models.ScoredPoint]:
        return self.client.query_points(
            collection_name=self.collection,
            query=dense,
            using=DENSE_VECTOR,
            limit=limit,
            with_payload=False,
        ).points

    def search_hybrid(
        self,
        dense: list[float],
        sparse: models.SparseVector,
        limit: int,
        prefetch_k: int,
        with_text: bool = False,
    ) -> list[models.ScoredPoint]:
        prefetch_limit = max(prefetch_k, limit)
        return self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE_VECTOR, limit=prefetch_limit),
                models.Prefetch(query=sparse, using=SPARSE_VECTOR, limit=prefetch_limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=[TEXT_FIELD] if with_text else False,
        ).points

    def ping(self) -> None:
        self.client.collection_exists(self.collection)

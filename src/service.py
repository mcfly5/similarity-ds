from config import Configuration
from loguru import logger
from src.embedder import Embedder
from src.reranker import Reranker
from src.schemas import Method, Record, SimilarRecord
from src.store import TEXT_FIELD, RecordStore
from src.utils.metrics import ErrorCodes, Measures, metric_sender


class ServiceError(Exception):
    """A dependency failed; `code` is the metric error code, also returned to the caller."""

    def __init__(self, code: str, message: str, http_status: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status


def _fail(code: str, what: str, err: Exception) -> ServiceError:
    logger.error(f"{what} failed: {err!r}")
    metric_sender.send_metric(name=Measures.error_code, value=code)
    return ServiceError(str(code), f"{what} failed: {err}")


class SimilarityService:
    def __init__(
        self,
        conf: Configuration,
        embedder: Embedder,
        store: RecordStore,
        reranker: Reranker,
    ) -> None:
        self.conf = conf
        self.embedder = embedder
        self.store = store
        self.reranker = reranker

    def search(self, record: str, limit: int, method: Method) -> list[SimilarRecord]:
        try:
            dense = self.embedder.dense([record])[0]
            sparse = self.embedder.sparse_query(record) if method != Method.dense else None
        except Exception as err:
            raise _fail(ErrorCodes.EMBEDDINGS_ERROR, "embedding", err) from err

        try:
            if method == Method.dense:
                points = self.store.search_dense(dense, limit)
            elif method == Method.hybrid:
                points = self.store.search_hybrid(dense, sparse, limit, self.conf.prefetch_k)
            else:
                points = self.store.search_hybrid(
                    dense,
                    sparse,
                    max(self.conf.rerank_candidates, limit),
                    self.conf.prefetch_k,
                    with_text=True,
                )
        except Exception as err:
            raise _fail(ErrorCodes.QDRANT_ERROR, "qdrant search", err) from err

        if method != Method.rerank:
            return [SimilarRecord(record_id=p.id, score=p.score) for p in points]
        if not points:
            return []
        try:
            ranked = self.reranker.rerank(
                record, [p.payload[TEXT_FIELD] for p in points], top_n=limit
            )
        except Exception as err:
            # No fallback to the RRF order: the scores would silently change meaning.
            raise _fail(ErrorCodes.RERANKER_ERROR, "rerank", err) from err
        return [SimilarRecord(record_id=points[i].id, score=score) for i, score in ranked]

    def upsert(self, records: list[Record]) -> int:
        texts = [r.text for r in records]
        try:
            dense = self.embedder.dense(texts)
            sparse = self.embedder.sparse_documents(texts)
        except Exception as err:
            raise _fail(ErrorCodes.EMBEDDINGS_ERROR, "embedding", err) from err
        try:
            self.store.upsert([r.record_id for r in records], texts, dense, sparse)
        except Exception as err:
            raise _fail(ErrorCodes.QDRANT_ERROR, "qdrant upsert", err) from err
        return len(records)

    def delete(self, record_id: int) -> None:
        try:
            self.store.delete(record_id)
        except Exception as err:
            raise _fail(ErrorCodes.QDRANT_ERROR, "qdrant delete", err) from err


def build_service(conf: Configuration) -> SimilarityService:
    """Real clients; creates the collection if it doesn't exist."""
    from src.store import get_qdrant_client

    embedder = Embedder(conf)
    store = RecordStore(get_qdrant_client(conf), conf.qdrant_collection)
    store.ensure_collection(embedder.dense_size())
    logger.info(
        f"Collection '{conf.qdrant_collection}' ready; embedder {conf.embedder_name}, "
        f"reranker {conf.reranker_name}, default method {conf.default_method}"
    )
    return SimilarityService(conf, embedder, store, Reranker(conf))

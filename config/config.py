from configuration import DigitalConfig, utils


class Configuration(DigitalConfig):
    # Qdrant
    qdrant_url: str = 'https://qdrant.k8s-test'
    qdrant_collection: str = 'records'
    qdrant_verify_ssl: bool = False
    qdrant_timeout: int = 30
    # Dense embeddings, served by Infinity (OpenAI-compatible API); the name must match its model id.
    embedder_name: str = 'models/USER-bge-m3'
    emb_base_url: str = 'http://infinity:7997'
    emb_api_key: str = ''
    emb_verify_ssl: bool = False
    emb_timeout: int = 30
    # Cross-encoder for method=rerank, served by Infinity (POST /rerank).
    reranker_name: str = 'models/bge-reranker-v2-m3'
    reranker_base_url: str = 'http://infinity:7997'
    reranker_api_key: str = ''
    reranker_verify_ssl: bool = False
    reranker_timeout: int = 60
    # BM25 stemmer/stopwords language; changing it requires re-indexing.
    bm25_language: str = 'english'
    # Search
    default_method: str = 'dense'  # dense | hybrid | rerank
    prefetch_k: int = 50  # candidates per branch (dense / BM25) for hybrid
    rerank_candidates: int = 50  # hybrid candidates passed to the reranker
    max_limit: int = 100  # max `limit` of a request
    max_record_chars: int = 20000  # max length of a record text

    @property
    def app_name(self) -> str:
        return utils.get_app_name()

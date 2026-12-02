import httpx
from config import Configuration


class Reranker:
    """Cross-encoder served by Infinity (POST /rerank)."""

    def __init__(self, conf: Configuration, client: httpx.Client | None = None) -> None:
        self.conf = conf
        headers = (
            {"Authorization": f"Bearer {conf.reranker_api_key}"}
            if conf.reranker_api_key
            else None
        )
        self.client = client or httpx.Client(
            base_url=conf.reranker_base_url,
            headers=headers,
            timeout=conf.reranker_timeout,
            verify=conf.reranker_verify_ssl,
        )

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """(index in documents, relevance score) of the top_n documents, best first."""
        response = self.client.post(
            "/rerank",
            json={
                "model": self.conf.reranker_name,
                "query": query,
                "documents": documents,
                "return_documents": False,
                "top_n": top_n,
            },
        )
        response.raise_for_status()
        results = sorted(
            response.json()["results"], key=lambda r: r["relevance_score"], reverse=True
        )
        return [(r["index"], float(r["relevance_score"])) for r in results[:top_n]]

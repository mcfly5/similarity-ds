"""Stubs for the in-house modules and offline fakes for Infinity.

`configuration` (DigitalConfig) and `src.utils.metrics` come from the base image
the service is deployed into; they're replaced here before the code is imported.
Qdrant is real, in memory (QdrantClient(":memory:")).
"""

import re
import sys
import types
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
from pydantic import BaseModel


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


class DigitalConfig(BaseModel):
    pass


class Measures:
    error_code = "error_code"


class ErrorCodes:
    EMBEDDINGS_ERROR = "EMBEDDINGS_ERROR"
    QDRANT_ERROR = "QDRANT_ERROR"
    RERANKER_ERROR = "RERANKER_ERROR"


metric_sender = MagicMock(name="metric_sender")

_module("configuration", DigitalConfig=DigitalConfig, utils=SimpleNamespace(get_app_name=lambda: "similarity"))

import src  # noqa: E402  (namespace package)

_module("src.utils")
_module("src.utils.metrics", Measures=Measures, ErrorCodes=ErrorCodes, metric_sender=metric_sender)

from config import Configuration  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.reranker import Reranker  # noqa: E402
from src.service import SimilarityService  # noqa: E402
from src.store import RecordStore  # noqa: E402

DIM = 32


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bucket(word: str, n: int) -> int:
    return zlib.crc32(word.encode()) % n


class FakeOpenAI:
    """Dense embeddings: normalized bag of hashed words, so shared words mean similar."""

    def __init__(self) -> None:
        self.fail = False
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, input, model, encoding_format):
        if self.fail:
            raise RuntimeError("infinity down")
        data = []
        for i, text in enumerate(input):
            v = np.zeros(DIM)
            for w in words(text):
                v[bucket(w, DIM)] += 1
            v = v / (np.linalg.norm(v) or 1)
            data.append(SimpleNamespace(index=i, embedding=v.tolist()))
        return SimpleNamespace(data=list(reversed(data)))  # order is restored by index


class FakeBM25:
    def _one(self, text):
        counts: dict[int, float] = {}
        for w in words(text):
            counts[bucket(w, 10_000)] = counts.get(bucket(w, 10_000), 0) + 1.0
        return SimpleNamespace(
            indices=np.array(list(counts), dtype=np.int64),
            values=np.array(list(counts.values())),
        )

    def embed(self, texts):
        return (self._one(t) for t in texts)

    def query_embed(self, text):
        return iter([self._one(text)])


def overlap_rerank(state: dict):
    """Infinity /rerank stand-in: score = share of query words found in the document."""

    def handler(request: httpx.Request) -> httpx.Response:
        if state.get("fail"):
            return httpx.Response(503, json={"error": "down"})
        body = __import__("json").loads(request.content)
        state["last"] = body
        q = set(words(body["query"]))
        results = [
            {"index": i, "relevance_score": len(q & set(words(d))) / max(len(q), 1)}
            for i, d in enumerate(body["documents"])
        ]
        return httpx.Response(200, json={"results": results})

    return handler


@pytest.fixture(autouse=True)
def _reset_metrics():
    metric_sender.reset_mock()
    yield


@pytest.fixture
def sent_errors():
    return lambda: [
        c.kwargs["value"]
        for c in metric_sender.send_metric.call_args_list
        if c.kwargs.get("name") == Measures.error_code
    ]


@pytest.fixture
def conf() -> Configuration:
    return Configuration(qdrant_collection="records", max_limit=20, max_record_chars=5000)


@pytest.fixture
def rerank_state() -> dict:
    return {}


@pytest.fixture
def service(conf, rerank_state) -> SimilarityService:
    embedder = Embedder(conf, client=FakeOpenAI(), bm25=FakeBM25())
    store = RecordStore(QdrantClient(":memory:"), conf.qdrant_collection)
    store.ensure_collection(embedder.dense_size())
    reranker = Reranker(
        conf,
        client=httpx.Client(
            base_url="http://infinity.test", transport=httpx.MockTransport(overlap_rerank(rerank_state))
        ),
    )
    return SimilarityService(conf, embedder, store, reranker)


RECORDS = {
    1: "the cat sat on the mat and looked at the dog",
    2: "quarterly revenue grew because of strong cloud sales",
    3: "a dog chased the cat across the garden",
    4: "the central bank raised interest rates again this year",
    5: "cloud sales and revenue forecasts for the next quarter",
}

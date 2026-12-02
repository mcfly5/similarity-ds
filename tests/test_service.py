import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse
from src.schemas import Method, Record
from src.service import ServiceError
from src.store import RecordStore

from conftest import RECORDS, DIM


@pytest.fixture
def loaded(service):
    service.upsert([Record(record_id=i, text=t) for i, t in RECORDS.items()])
    return service


@pytest.mark.parametrize("method", list(Method))
def test_exact_copy_comes_first(loaded, method):
    result = loaded.search(RECORDS[2], limit=3, method=method)
    assert result[0].record_id == 2
    assert len(result) == 3
    assert [r.score for r in result] == sorted((r.score for r in result), reverse=True)


@pytest.mark.parametrize("method", list(Method))
def test_related_records_rank_above_unrelated(loaded, method):
    ids = [r.record_id for r in loaded.search("revenue from cloud sales", limit=2, method=method)]
    assert set(ids) == {2, 5}


def test_dense_score_is_cosine(loaded):
    top = loaded.search(RECORDS[4], limit=1, method=Method.dense)[0]
    assert top.record_id == 4
    assert top.score == pytest.approx(1.0, abs=1e-5)


def test_rerank_scores_come_from_reranker(loaded, rerank_state):
    result = loaded.search(RECORDS[1], limit=2, method=Method.rerank)
    assert result[0].record_id == 1 and result[0].score == pytest.approx(1.0)
    assert rerank_state["last"]["top_n"] == 2
    # all hybrid candidates were sent, not only `limit`
    assert len(rerank_state["last"]["documents"]) == len(RECORDS)


def test_limit_larger_than_collection(loaded):
    assert len(loaded.search(RECORDS[1], limit=50, method=Method.hybrid)) == len(RECORDS)


def test_empty_collection(service):
    for method in Method:
        assert service.search("anything", limit=5, method=method) == []


def test_upsert_overwrites_and_delete(loaded):
    loaded.upsert([Record(record_id=4, text="cloud revenue and cloud sales")])
    assert loaded.store.client.count("records").count == len(RECORDS)
    ids = [r.record_id for r in loaded.search("cloud revenue", limit=3, method=Method.dense)]
    assert 4 in ids
    loaded.delete(4)
    loaded.delete(999)  # missing id is not an error
    assert loaded.store.client.count("records").count == len(RECORDS) - 1


def test_embedding_failure(loaded, sent_errors):
    loaded.embedder.client.fail = True
    with pytest.raises(ServiceError) as err:
        loaded.search("x", limit=1, method=Method.dense)
    assert err.value.code == "EMBEDDINGS_ERROR"
    assert sent_errors() == ["EMBEDDINGS_ERROR"]


def test_qdrant_failure(loaded, sent_errors):
    loaded.store.collection = "missing"
    with pytest.raises(ServiceError) as err:
        loaded.search("x", limit=1, method=Method.hybrid)
    assert err.value.code == "QDRANT_ERROR"
    assert sent_errors() == ["QDRANT_ERROR"]


def test_reranker_failure_is_not_hidden(loaded, rerank_state, sent_errors):
    rerank_state["fail"] = True
    with pytest.raises(ServiceError) as err:
        loaded.search("cat", limit=1, method=Method.rerank)
    assert err.value.code == "RERANKER_ERROR"
    assert sent_errors() == ["RERANKER_ERROR"]


def test_dense_size_mismatch(service):
    with pytest.raises(RuntimeError, match="dense size"):
        service.store.ensure_collection(DIM + 1)
    service.store.ensure_collection(DIM)  # same size: no error


def test_upsert_splits_batch_on_413():
    calls = []

    class Client:
        def upsert(self, collection_name, points):
            calls.append(len(points))
            if len(points) > 2:
                raise UnexpectedResponse(413, "Too Large", b"", None)

    store = RecordStore(Client(), "records")
    n = 5
    sparse = models.SparseVector(indices=[0], values=[1.0])
    store.upsert(list(range(n)), ["t"] * n, [[0.0]] * n, [sparse] * n)
    # 5 -> 2 + 3 -> 2 + (1 + 2): every point is stored exactly once
    assert calls == [5, 2, 3, 1, 2]

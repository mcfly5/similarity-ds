import pytest
from fastapi.testclient import TestClient
from src.app import create_app

from conftest import RECORDS


@pytest.fixture
def client(conf, service):
    with TestClient(create_app(conf, lambda _: service)) as c:
        yield c


@pytest.fixture
def loaded(client):
    body = {"records": [{"record_id": i, "text": t} for i, t in RECORDS.items()]}
    response = client.put("/records", json=body)
    assert response.status_code == 200, response.text
    assert response.json() == {"upserted": len(RECORDS)}
    return client


def test_similar_contract(loaded):
    response = loaded.post("/similar", json={"record": RECORDS[3], "limit": 2})
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body) == 2
    assert set(body[0]) == {"record_id", "score"}
    assert body[0]["record_id"] == 3
    assert isinstance(body[0]["score"], float)


@pytest.mark.parametrize("method", ["dense", "hybrid", "rerank"])
def test_similar_methods(loaded, method):
    response = loaded.post("/similar", json={"record": RECORDS[5], "limit": 1, "method": method})
    assert response.status_code == 200, response.text
    assert response.json()[0]["record_id"] == 5


@pytest.mark.parametrize(
    "body",
    [
        {"record": "", "limit": 1},
        {"record": "x", "limit": 0},
        {"record": "x", "limit": 21},  # max_limit = 20 in the test config
        {"record": "x" * 5001, "limit": 1},  # max_record_chars = 5000
        {"record": "x", "limit": 1, "method": "bm25"},
        {"limit": 1},
    ],
)
def test_similar_validation(client, body):
    assert client.post("/similar", json=body).status_code == 422


@pytest.mark.parametrize(
    "records",
    [
        [{"record_id": -1, "text": "x"}],
        [{"record_id": 1, "text": ""}],
        [{"record_id": 1, "text": "a"}, {"record_id": 1, "text": "b"}],
        [],
    ],
)
def test_upsert_validation(client, records):
    assert client.put("/records", json={"records": records}).status_code == 422


def test_delete(loaded):
    response = loaded.delete("/records/3")
    assert response.json() == {"deleted": 3}
    ids = [r["record_id"] for r in loaded.post("/similar", json={"record": RECORDS[3], "limit": 10}).json()]
    assert 3 not in ids
    assert loaded.delete("/records/-1").status_code == 422


def test_dependency_error_is_502(loaded, rerank_state):
    rerank_state["fail"] = True
    response = loaded.post("/similar", json={"record": "cat", "limit": 1, "method": "rerank"})
    assert response.status_code == 502
    assert response.json()["error_code"] == "RERANKER_ERROR"


def test_health(client, service):
    assert client.get("/health").json() == {"status": "ok"}
    service.store.ping = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    assert client.get("/health").status_code == 503

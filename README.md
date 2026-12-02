# similarity-ds

FastAPI service that finds the stored records most similar to a given text (~2K chars). Qdrant is the store; embeddings and the reranker are served by Infinity. `configuration` (`DigitalConfig`) and `src.utils.metrics` come from the base image, as in the main service.

Run from the repo root:

```
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

On startup the service probes the embedder for the dense size and creates the collection if it doesn't exist. If the collection exists with another dense size, startup fails.

## API

### `POST /similar`

```json
{"record": "text of the record ...", "limit": 10, "method": "dense"}
```

`method` is optional (`default_method` from the config). Response, best first:

```json
[{"record_id": 42, "score": 0.93}, {"record_id": 7, "score": 0.88}]
```

| `method` | How | `score` |
|---|---|---|
| `dense` | cosine search on the bge-m3 embedding of the whole record | cosine similarity, can be thresholded |
| `hybrid` | dense + BM25 candidates (`prefetch_k` each), fused with RRF | RRF score: rank-based, don't threshold it or compare it across requests |
| `rerank` | `rerank_candidates` hybrid candidates, re-scored by the cross-encoder against the record | reranker relevance |

An exact copy of a stored record is returned like any other record, usually first (cosine ≈ 1 for `dense`).

`limit` is 1..`max_limit`; `record` is 1..`max_record_chars` characters. Otherwise the response is 422.

### `PUT /records`

```json
{"records": [{"record_id": 42, "text": "..."}]}
```

Inserts or replaces records, at most 256 per call. `record_id` is the Qdrant point id, so it must be a non-negative integer, unique within the request. Response: `{"upserted": n}`.

### `DELETE /records/{record_id}`

Response: `{"deleted": record_id}`. Deleting a missing record isn't an error.

### `GET /health`

`{"status": "ok"}` when Qdrant answers, 503 otherwise.

### Errors

A failure of a dependency returns 502 with `{"error_code", "detail"}` and sends the same code with `metric_sender` (`Measures.error_code`):

| `error_code` | When |
|---|---|
| `EMBEDDINGS_ERROR` | the dense or BM25 embedding failed |
| `QDRANT_ERROR` | the Qdrant search, upsert or delete failed |
| `RERANKER_ERROR` | the reranker failed (`method=rerank`). There is no fallback to the hybrid order, because the scores would change meaning. |

## Collection schema

There is one point per record, with no chunking: ~2K chars is well within the embedder's context.

- The point id is `record_id`.
- Vectors:
  - `emb`: dense, cosine distance
  - `bm25`: sparse, `Modifier.IDF`, fastembed `Qdrant/BM25` loaded from `./models`
- The payload holds `text`, which the reranker uses.

Re-index the collection into a new one after changing `embedder_name` or `bm25_language`.

## Bulk load

```
python scripts/load_records.py records.csv [--collection records_v2] [--batch 32]
```

The CSV needs the columns `record_id` and `text`; other columns are ignored. The delimiter (`,`, `;` or tab) is detected from the header. The script uses the same code as `PUT /records`. It exits with 1 if any row is invalid or any batch fails.

## Configuration (`config/config.py`)

| Field | Default | Meaning |
|---|---|---|
| `qdrant_url`, `qdrant_collection` | — , `records` | Qdrant endpoint (HTTPS, port 443) and collection |
| `qdrant_verify_ssl`, `qdrant_timeout` | `False`, `30` | |
| `emb_base_url`, `emb_api_key`, `embedder_name` | | Infinity embeddings (OpenAI-compatible API) |
| `emb_verify_ssl`, `emb_timeout` | `False`, `30` | |
| `reranker_base_url`, `reranker_api_key`, `reranker_name` | | Infinity `/rerank` |
| `reranker_verify_ssl`, `reranker_timeout` | `False`, `60` | |
| `bm25_language` | `english` | BM25 stemmer and stopwords, e.g. `russian` |
| `default_method` | `dense` | method used when the request has none |
| `prefetch_k` | `50` | candidates per branch for `hybrid` / `rerank` |
| `rerank_candidates` | `50` | hybrid candidates sent to the reranker |
| `max_limit` | `100` | max `limit` |
| `max_record_chars` | `20000` | max record length |

## Tests

```
pip install -r requirements-test.txt
pytest
```

Qdrant runs in memory (`QdrantClient(":memory:")`). Infinity (embeddings, reranker) is replaced by fakes, and `configuration` and `src.utils.metrics` are stubbed in `tests/conftest.py`.

from enum import Enum

from pydantic import BaseModel, Field


class Method(str, Enum):
    dense = "dense"  # cosine similarity of the dense embeddings
    hybrid = "hybrid"  # dense + BM25 fused with RRF (rank-based score)
    rerank = "rerank"  # hybrid candidates re-scored by the cross-encoder


# Length limits come from the configuration and are checked in the routes,
# so the models only hold the static constraints.
class SimilarRequest(BaseModel):
    record: str = Field(min_length=1, description="text of the record to find similar ones for")
    limit: int = Field(default=10, ge=1, description="number of records to return")
    method: Method | None = Field(
        default=None, description="similarity method; the service default if omitted"
    )


class SimilarRecord(BaseModel):
    record_id: int
    score: float


class Record(BaseModel):
    record_id: int = Field(ge=0, description="Qdrant point id, must be a non-negative integer")
    text: str = Field(min_length=1)


class UpsertRequest(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=256)


class UpsertResponse(BaseModel):
    upserted: int


class DeleteResponse(BaseModel):
    deleted: int


class ErrorResponse(BaseModel):
    error_code: str
    detail: str

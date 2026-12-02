"""Similar records service.

Run from the repo root:  uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from collections.abc import Callable
from contextlib import asynccontextmanager

from config import Configuration
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse
from loguru import logger
from src.schemas import (
    DeleteResponse,
    ErrorResponse,
    Method,
    SimilarRecord,
    SimilarRequest,
    UpsertRequest,
    UpsertResponse,
)
from src.service import ServiceError, SimilarityService, build_service

ERRORS = {502: {"model": ErrorResponse}}


def create_app(
    conf: Configuration | None = None,
    service_factory: Callable[[Configuration], SimilarityService] = build_service,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.conf = conf or Configuration()
        app.state.service = service_factory(app.state.conf)
        yield

    app = FastAPI(title="Similar records", lifespan=lifespan)

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, err: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=err.http_status,
            content={"error_code": err.code, "detail": str(err)},
        )

    def service(request: Request) -> SimilarityService:
        return request.app.state.service

    @app.post("/similar", response_model=list[SimilarRecord], responses=ERRORS)
    def similar(body: SimilarRequest, request: Request) -> list[SimilarRecord]:
        """Records most similar to `record`, best first.

        score: cosine similarity for `dense`; RRF score (rank-based, don't threshold)
        for `hybrid`; cross-encoder relevance for `rerank`.
        """
        conf = request.app.state.conf
        if body.limit > conf.max_limit:
            raise HTTPException(422, f"limit must be <= {conf.max_limit}")
        if len(body.record) > conf.max_record_chars:
            raise HTTPException(422, f"record must be <= {conf.max_record_chars} chars")
        method = body.method or Method(conf.default_method)
        return service(request).search(body.record, body.limit, method)

    @app.put("/records", response_model=UpsertResponse, responses=ERRORS)
    def upsert_records(body: UpsertRequest, request: Request) -> UpsertResponse:
        """Insert or replace records (by record_id)."""
        conf = request.app.state.conf
        too_long = [r.record_id for r in body.records if len(r.text) > conf.max_record_chars]
        if too_long:
            raise HTTPException(
                422, f"text longer than {conf.max_record_chars} chars: {too_long}"
            )
        ids = [r.record_id for r in body.records]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "duplicate record_id in the request")
        return UpsertResponse(upserted=service(request).upsert(body.records))

    @app.delete("/records/{record_id}", response_model=DeleteResponse, responses=ERRORS)
    def delete_record(request: Request, record_id: int = Path(ge=0)) -> DeleteResponse:
        """Delete a record; deleting a missing record is not an error."""
        service(request).delete(record_id)
        return DeleteResponse(deleted=record_id)

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        try:
            service(request).store.ping()
        except Exception as err:
            logger.error(f"Health check failed: {err!r}")
            return JSONResponse(status_code=503, content={"status": "qdrant unavailable"})
        return JSONResponse(content={"status": "ok"})

    return app


app = create_app()

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.routes.search import search_free_text
from app.db.database import SessionLocal, get_db
from app.services.hybrid_service import hybrid_search_service
from app.services.corpus_service import corpus_service
from app.services.lexical_index_service import search_lexical


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/search",
    tags=["Hybrid Search"],
)


class CombinedSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Consulta textual")
    mode: Literal["hybrid", "separate"] = Field(
        "hybrid",
        description="Fusão explicável ou rankings separados",
    )
    top_k: int = Field(10, gt=0, le=1000)
    min_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Score mínimo do BM25",
    )
    ner_threshold: float = Field(
        85.0,
        ge=0.0,
        le=100.0,
        description="Threshold do fuzzy matching NER",
    )
    bm25_weight: float = Field(0.6, ge=0.0, le=1.0)
    ner_weight: float = Field(0.4, ge=0.0, le=1.0)
    corpus_id: str | None = None
    candidate_document_ids: list[str] | None = Field(default=None, max_length=10000)


def _restrict_ner_candidates(
    results: list[dict], candidate_document_ids: set[str] | None
) -> list[dict]:
    """Apply the experimental common pool before score fusion.

    BM25 was already filtered before this route. Applying the same pool to NER
    prevents out-of-protocol entity results from occupying hybrid top-K ranks
    and then being discarded later by the frontend evaluator.
    """

    if candidate_document_ids is None:
        return results
    filtered = [item for item in results if str(item.get("id")) in candidate_document_ids]
    for rank, item in enumerate(filtered, start=1):
        item["rank"] = rank
    return filtered


def _search_bm25_in_new_session(
    query: str,
    top_k: int,
    min_score: float,
    corpus_id: str,
    candidate_document_ids: set[str] | None,
):
    """Run the synchronous DB/vector operation in its own session/thread."""

    db = SessionLocal()
    try:
        from sqlalchemy import func, select
        from app.db.models import Document
        corpus_size = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)) or 0)
        method, results = search_lexical(
            db,
            corpus_id,
            query,
            # Each source must provide a sufficiently broad ranked list for
            # score fusion; otherwise a discarded BM25 candidate can never
            # be rescued by a strong NER score.
            top_k=(min(max(top_k * 10, top_k), 1000) if candidate_document_ids is not None else max(top_k, corpus_size)),
            min_score=min_score,
            candidate_document_ids=candidate_document_ids,
        )
        if method == "tfidf":
            for result in results:
                result["bm25_score"] = result["score"]
        return results
    finally:
        db.close()


@router.post("/combined")
async def search_combined(
    request: CombinedSearchRequest,
    db: Session = Depends(get_db),
):
    # NER calls its remote extractor asynchronously. BM25 runs in parallel
    # with a separate SQLAlchemy session because sessions are not thread-safe.
    corpus_id = request.corpus_id or corpus_service.active_id(db)
    lexical_method = corpus_service.lexical_method(db, corpus_id)
    ner_task = asyncio.create_task(
        search_free_text(
            query=request.query,
            threshold=request.ner_threshold,
            db=db,
            corpus_id=corpus_id,
        )
    )
    bm25_task = asyncio.to_thread(
        _search_bm25_in_new_session,
        request.query,
        request.top_k,
        request.min_score,
        corpus_id,
        set(request.candidate_document_ids) if request.candidate_document_ids else None,
    )
    ner_response, bm25_results = await asyncio.gather(ner_task, bm25_task)
    candidate_document_ids = set(request.candidate_document_ids) if request.candidate_document_ids else None
    ner_results = _restrict_ner_candidates(ner_response["documentos"], candidate_document_ids)

    if request.mode == "separate":
        return {
            "query": request.query,
            "corpus_id": corpus_id,
            "lexical_method": lexical_method,
            "mode": "separate",
            "ner": {
                "results": ner_results[: request.top_k],
                "total_documents": ner_response["total_documentos"],
                "entities_identified": ner_response["entidades_identificadas_ner"],
                "entity_matches": ner_response["resultados_entidades"],
            },
            "bm25": {
                "results": bm25_results,
                "total_documents": len(bm25_results),
            },
        }

    if request.bm25_weight == 0 and request.ner_weight == 0:
        return {
            "query": request.query,
            "corpus_id": corpus_id,
            "lexical_method": lexical_method,
            "mode": "hybrid",
            "results": [],
            "message": "Pelo menos um peso deve ser maior que zero.",
        }

    results = hybrid_search_service.fuse(
        bm25_results,
        ner_results,
        top_k=request.top_k,
        bm25_weight=request.bm25_weight,
        ner_weight=request.ner_weight,
    )

    logger.info(
        'Combined search query="%s" mode=%s bm25=%s ner=%s results=%s',
        request.query,
        request.mode,
        len(bm25_results),
        len(ner_results),
        len(results),
    )
    return {
        "query": request.query,
        "corpus_id": corpus_id,
        "lexical_method": lexical_method,
        "mode": "hybrid",
        "weights": {
            "bm25": request.bm25_weight,
            "ner": request.ner_weight,
        },
        "results": results,
        "ner_analysis": {
            "entities_identified": ner_response["entidades_identificadas_ner"],
            "entity_matches": ner_response["resultados_entidades"],
        },
    }

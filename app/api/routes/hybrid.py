import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.routes.search import search_free_text
from app.db.database import SessionLocal, get_db
from app.services.hybrid_service import hybrid_search_service
from app.services.tfidf_service import tfidf_service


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
        0.05,
        ge=0.0,
        le=1.0,
        description="Score mínimo do TF-IDF",
    )
    ner_threshold: float = Field(
        90.0,
        ge=0.0,
        le=100.0,
        description="Threshold do fuzzy matching NER",
    )
    tfidf_weight: float = Field(0.6, ge=0.0, le=1.0)
    ner_weight: float = Field(0.4, ge=0.0, le=1.0)


def _search_tfidf_in_new_session(
    query: str,
    top_k: int,
    min_score: float,
):
    """Run the synchronous DB/vector operation in its own session/thread."""

    db = SessionLocal()
    try:
        return tfidf_service.search_db(
            db,
            query,
            top_k=top_k,
            min_score=min_score,
        )
    finally:
        db.close()


@router.post("/combined")
async def search_combined(
    request: CombinedSearchRequest,
    db: Session = Depends(get_db),
):
    # NER calls its remote extractor asynchronously. TF-IDF runs in parallel
    # with a separate SQLAlchemy session because sessions are not thread-safe.
    ner_task = asyncio.create_task(
        search_free_text(
            query=request.query,
            threshold=request.ner_threshold,
            db=db,
        )
    )
    tfidf_task = asyncio.to_thread(
        _search_tfidf_in_new_session,
        request.query,
        request.top_k,
        request.min_score,
    )
    ner_response, tfidf_results = await asyncio.gather(ner_task, tfidf_task)
    ner_results = ner_response["documentos"]

    if request.mode == "separate":
        return {
            "query": request.query,
            "mode": "separate",
            "ner": {
                "results": ner_results[: request.top_k],
                "total_documents": ner_response["total_documentos"],
                "entities_identified": ner_response["entidades_identificadas_ner"],
                "entity_matches": ner_response["resultados_entidades"],
            },
            "tfidf": {
                "results": tfidf_results,
                "total_documents": len(tfidf_results),
            },
        }

    if request.tfidf_weight == 0 and request.ner_weight == 0:
        return {
            "query": request.query,
            "mode": "hybrid",
            "results": [],
            "message": "Pelo menos um peso deve ser maior que zero.",
        }

    results = hybrid_search_service.fuse(
        tfidf_results,
        ner_results,
        top_k=request.top_k,
        tfidf_weight=request.tfidf_weight,
        ner_weight=request.ner_weight,
    )

    logger.info(
        'Combined search query="%s" mode=%s tfidf=%s ner=%s results=%s',
        request.query,
        request.mode,
        len(tfidf_results),
        len(ner_results),
        len(results),
    )
    return {
        "query": request.query,
        "mode": "hybrid",
        "weights": {
            "tfidf": request.tfidf_weight,
            "ner": request.ner_weight,
        },
        "results": results,
        "ner_analysis": {
            "entities_identified": ner_response["entidades_identificadas_ner"],
            "entity_matches": ner_response["resultados_entidades"],
        },
    }

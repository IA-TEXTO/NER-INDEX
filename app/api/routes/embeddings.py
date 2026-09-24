from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.embedding_service import get_embedding_service
from app.services.corpus_service import corpus_service


router = APIRouter(
    prefix="/search",
    tags=["Embedding Search"],
)


class EmbeddingSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Consulta textual")
    top_k: int = Field(10, gt=0, le=1000, description="Número máximo de resultados")
    min_score: float = Field(
        0.25,
        ge=-1.0,
        le=1.0,
        description="Score mínimo experimental de similaridade semântica",
    )
    corpus_id: str | None = None
    candidate_document_ids: list[str] | None = Field(default=None, max_length=10000)


@router.post("/embeddings")
def search_embeddings(
    request: EmbeddingSearchRequest,
    db: Session = Depends(get_db),
):
    try:
        corpus_id = request.corpus_id or corpus_service.active_id(db)
        embedding_service = get_embedding_service(corpus_id)
        results = embedding_service.search_db(
            db,
            request.query,
            top_k=request.top_k,
            min_score=request.min_score,
            corpus_id=corpus_id,
            candidate_document_ids=set(request.candidate_document_ids) if request.candidate_document_ids else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Índice de embeddings indisponível: {exc}",
        ) from exc

    return {
        "query": request.query,
        "top_k": request.top_k,
        "min_score": request.min_score,
        "corpus_id": corpus_id,
        "model_name": embedding_service.model_name,
        "results": results,
    }


@router.post("/embeddings/rebuild")
def rebuild_embeddings(db: Session = Depends(get_db)):
    try:
        corpus_id = corpus_service.active_id(db)
        embedding_service = get_embedding_service(corpus_id)
        stats = embedding_service.rebuild_for_corpus(db, corpus_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível construir o índice de embeddings: {exc}",
        ) from exc
    return {
        "status": "ok",
        "corpus_id": corpus_id,
        "model_name": embedding_service.model_name,
        "index": stats,
    }


@router.get("/embeddings/status")
def embeddings_status(db: Session = Depends(get_db)):
    corpus_id = corpus_service.active_id(db)
    embedding_service = get_embedding_service(corpus_id)
    return {"corpus_id": corpus_id, **embedding_service.status()}

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.embedding_service import embedding_service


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


@router.post("/embeddings")
def search_embeddings(
    request: EmbeddingSearchRequest,
    db: Session = Depends(get_db),
):
    try:
        results = embedding_service.search_db(
            db,
            request.query,
            top_k=request.top_k,
            min_score=request.min_score,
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
        "model_name": embedding_service.model_name,
        "results": results,
    }


@router.post("/embeddings/rebuild")
def rebuild_embeddings(db: Session = Depends(get_db)):
    try:
        stats = embedding_service.rebuild(db)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível construir o índice de embeddings: {exc}",
        ) from exc
    return {
        "status": "ok",
        "model_name": embedding_service.model_name,
        "index": stats,
    }


@router.get("/embeddings/status")
def embeddings_status():
    return embedding_service.status()

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.tfidf_service import tfidf_service


router = APIRouter(
    prefix="/search",
    tags=["TF-IDF Search"],
)


class TfidfSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Consulta textual")
    top_k: int = Field(10, gt=0, le=1000, description="Número máximo de resultados")
    min_score: float = Field(
        0.05,
        ge=0.0,
        le=1.0,
        description="Score mínimo experimental de similaridade de cosseno",
    )


@router.post("/tfidf")
def search_tfidf(
    request: TfidfSearchRequest,
    db: Session = Depends(get_db),
):
    results = tfidf_service.search_db(
        db,
        request.query,
        top_k=request.top_k,
        min_score=request.min_score,
    )
    return {
        "query": request.query,
        "top_k": request.top_k,
        "min_score": request.min_score,
        "results": results,
    }


@router.post("/tfidf/rebuild")
def rebuild_tfidf(db: Session = Depends(get_db)):
    """Rebuild the complete corpus index after corpus changes or for experiments."""

    return {
        "status": "ok",
        "index": tfidf_service.rebuild(db),
    }

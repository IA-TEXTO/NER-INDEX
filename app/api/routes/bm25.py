from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service

router = APIRouter(prefix="/search", tags=["BM25 Search"])


class BM25SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(10, gt=0, le=1000)
    min_score: float = Field(0.0, ge=0.0, le=1.0,
                            description="Threshold do BM25 normalizado por consulta; valor experimental")
    corpus_id: str | None = None
    candidate_document_ids: list[str] | None = Field(default=None, max_length=10000)


@router.post("/bm25")
def search_bm25(request: BM25SearchRequest, db: Session = Depends(get_db)):
    corpus_id = request.corpus_id or corpus_service.active_id(db)
    candidates = set(request.candidate_document_ids) if request.candidate_document_ids else None
    results = get_bm25_service(corpus_id).search_db(db, request.query, top_k=request.top_k, min_score=request.min_score, corpus_id=corpus_id, candidate_document_ids=candidates)
    return {"query": request.query, "top_k": request.top_k, "min_score": request.min_score,
            "corpus_id": corpus_id, "model": "BM25 Okapi", "normalization": "max_per_query", "results": results}


@router.post("/bm25/rebuild")
def rebuild_bm25(db: Session = Depends(get_db)):
    corpus_id = corpus_service.active_id(db)
    return {"status": "ok", "corpus_id": corpus_id, "index": get_bm25_service(corpus_id).rebuild_for_corpus(db, corpus_id)}


@router.get("/bm25/status")
def bm25_status(db: Session = Depends(get_db)):
    corpus_id = corpus_service.active_id(db)
    return {"corpus_id": corpus_id, **get_bm25_service(corpus_id).status()}

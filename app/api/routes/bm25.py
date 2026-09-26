from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.corpus_service import corpus_service
from app.services.lexical_index_service import rebuild_lexical, search_lexical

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
    method, results = search_lexical(db, corpus_id, request.query, top_k=request.top_k, min_score=request.min_score, candidate_document_ids=candidates)
    if method == "tfidf":
        for result in results:
            result["bm25_score"] = result["score"]
    return {"query": request.query, "top_k": request.top_k, "min_score": request.min_score,
            "corpus_id": corpus_id, "method": method, "model": "TF-IDF cosine" if method == "tfidf" else "BM25 Okapi", "normalization": "max_per_query", "results": results}


class LexicalRebuildRequest(BaseModel):
    corpus_id: str | None = None
    method: str | None = Field(None, pattern="^(bm25|tfidf)$")


@router.post("/bm25/rebuild")
def rebuild_bm25(request: LexicalRebuildRequest | None = None, db: Session = Depends(get_db)):
    corpus_id = (request.corpus_id if request else None) or corpus_service.active_id(db)
    method, stats = rebuild_lexical(db, corpus_id, request.method if request else None)
    return {"status": "ok", "corpus_id": corpus_id, "method": method, "index": stats}


@router.get("/bm25/status")
def bm25_status(db: Session = Depends(get_db)):
    corpus_id = corpus_service.active_id(db)
    method = corpus_service.lexical_method(db, corpus_id)
    return {"corpus_id": corpus_id, "method": method}

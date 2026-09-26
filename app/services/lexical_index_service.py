"""Select and operate the lexical index configured for a corpus."""
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service
from app.services.tfidf_service import get_tfidf_service


def search_lexical(db, corpus_id: str, query: str, *, top_k: int = 10,
                   min_score: float = 0.0,
                   candidate_document_ids: set[str] | None = None):
    method = corpus_service.lexical_method(db, corpus_id)
    if method == "tfidf":
        service = get_tfidf_service(corpus_id)
        results = service.search_db(db, query, top_k=top_k, min_score=min_score,
                                    corpus_id=corpus_id,
                                    candidate_document_ids=candidate_document_ids)
        for result in results:
            result["tfidf_score"] = result["score"]
        return method, results
    service = get_bm25_service(corpus_id)
    return method, service.search_db(db, query, top_k=top_k, min_score=min_score,
                                     corpus_id=corpus_id,
                                     candidate_document_ids=candidate_document_ids)


def rebuild_lexical(db, corpus_id: str, method: str | None = None):
    if method is not None:
        corpus_service.set_lexical_method(db, corpus_id, method)
    selected = corpus_service.lexical_method(db, corpus_id)
    db.commit()
    service = get_tfidf_service(corpus_id) if selected == "tfidf" else get_bm25_service(corpus_id)
    stats = service.rebuild(db, corpus_id) if selected == "tfidf" else service.rebuild_for_corpus(db, corpus_id)
    return selected, stats

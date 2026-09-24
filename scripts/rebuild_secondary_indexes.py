#!/usr/bin/env python3
"""Rebuild BM25 and embeddings from the current PostgreSQL corpus."""

from __future__ import annotations

import json

from app.db.database import SessionLocal
from app.services.embedding_service import get_embedding_service
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service

db = SessionLocal()
try:
    corpus_id = corpus_service.active_id(db)
    print(json.dumps({
        "corpus_id": corpus_id,
        "bm25": get_bm25_service(corpus_id).rebuild_for_corpus(db, corpus_id),
        "embeddings": get_embedding_service(corpus_id).rebuild_for_corpus(db, corpus_id),
    }, ensure_ascii=False, indent=2))
finally:
    db.close()

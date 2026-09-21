#!/usr/bin/env python3
"""Rebuild TF-IDF and embeddings from the current PostgreSQL corpus."""

from __future__ import annotations

import json

from app.db.database import SessionLocal
from app.services.embedding_service import embedding_service
from app.services.tfidf_service import tfidf_service

db = SessionLocal()
try:
    print(json.dumps({
        "tfidf": tfidf_service.rebuild(db),
        "embeddings": embedding_service.rebuild(db),
    }, ensure_ascii=False, indent=2))
finally:
    db.close()


#!/usr/bin/env python3
"""Rebuild NER entities and mentions for the current document corpus.

Document text is not modified. The command clears only the derived NER index
(`entities` and `entity_mentions`) and extracts entities again from the same
`documents.content` used by BM25 and embeddings.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from sqlalchemy import delete, func, select

from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from scripts.import_juristcu import _extract_and_persist


def rebuild_ner_index_for_corpus(db, corpus_id: str, *, concurrency: int = 16, retries: int = 2) -> dict[str, int]:
    """Replace only one corpus's derived entity index."""
    documents = db.execute(
        select(Document).where(Document.corpus_id == corpus_id).order_by(Document.id)
    ).scalars().all()
    if not documents:
        return {"documents": 0, "ner_documents_processed": 0, "ner_documents_failed": 0, "ner_entities": 0, "ner_mentions": 0}
    db.execute(delete(EntityMention).where(EntityMention.document_id.in_([document.id for document in documents])))
    db.execute(delete(Entity).where(Entity.corpus_id == corpus_id))
    db.commit()
    stats = asyncio.run(_extract_and_persist(db, documents, concurrency=concurrency, retries=retries))
    return {
        "documents": len(documents),
        **stats,
        "persisted_entities": int(db.scalar(select(func.count()).select_from(Entity).where(Entity.corpus_id == corpus_id)) or 0),
        "persisted_mentions": int(db.scalar(select(func.count()).select_from(EntityMention).join(Document).where(Document.corpus_id == corpus_id)) or 0),
    }


def rebuild_ner_index(*, concurrency: int = 16, retries: int = 2, corpus_id: str = "default") -> dict[str, int]:
    db = SessionLocal()
    try:
        return rebuild_ner_index_for_corpus(db, corpus_id, concurrency=concurrency, retries=retries)
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--corpus-id", default="default")
    args = parser.parse_args()
    if args.concurrency < 1 or args.retries < 0:
        parser.error("--concurrency deve ser >= 1 e --retries deve ser >= 0")
    print(json.dumps(rebuild_ner_index(concurrency=args.concurrency, retries=args.retries, corpus_id=args.corpus_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

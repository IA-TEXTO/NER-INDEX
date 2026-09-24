"""Persistent corpus selection used to isolate all BertIndex strategies."""
from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import func, select, update

from app.db.migrations import DEFAULT_CORPUS_ID
from app.db.models import Corpus, Document, Entity, EntityMention


class CorpusService:
    DEFAULT_ID = DEFAULT_CORPUS_ID

    @staticmethod
    def normalize_id(value: str) -> str:
        normalized = re.sub(r"[^a-z0-9_-]+", "-", str(value).strip().lower()).strip("-")
        if not normalized:
            raise ValueError("Identificador de corpus vazio.")
        return normalized[:100]

    def active_id(self, db) -> str:
        corpus_id = db.scalar(select(Corpus.id).where(Corpus.is_active.is_(True)).limit(1))
        return str(corpus_id or self.DEFAULT_ID)

    def get_or_create(self, db, corpus_id: str, *, title: str, description: str = "", metadata: dict[str, Any] | None = None) -> Corpus:
        identifier = self.normalize_id(corpus_id)
        corpus = db.get(Corpus, identifier)
        if corpus is None:
            corpus = Corpus(id=identifier, title=title, description=description, metadata_json=json.dumps(metadata or {}, ensure_ascii=False))
            db.add(corpus)
            db.flush()
        elif metadata is not None:
            corpus.title = title
            corpus.description = description
            corpus.metadata_json = json.dumps(metadata, ensure_ascii=False)
        return corpus

    def activate(self, db, corpus_id: str) -> Corpus:
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            raise LookupError("Corpus não encontrado.")
        db.execute(update(Corpus).values(is_active=False))
        corpus.is_active = True
        db.commit()
        return corpus

    def list(self, db) -> list[dict[str, Any]]:
        document_counts = (
            select(Document.corpus_id.label("corpus_id"), func.count(Document.id).label("documents"))
            .group_by(Document.corpus_id)
            .subquery()
        )
        entity_counts = (
            select(Entity.corpus_id.label("corpus_id"), func.count(Entity.id).label("entities"))
            .group_by(Entity.corpus_id)
            .subquery()
        )
        mention_counts = (
            select(Document.corpus_id.label("corpus_id"), func.count(EntityMention.id).label("mentions"))
            .join(EntityMention, EntityMention.document_id == Document.id)
            .group_by(Document.corpus_id)
            .subquery()
        )
        rows = db.execute(
            select(Corpus, document_counts.c.documents, entity_counts.c.entities, mention_counts.c.mentions)
            .outerjoin(document_counts, document_counts.c.corpus_id == Corpus.id)
            .outerjoin(entity_counts, entity_counts.c.corpus_id == Corpus.id)
            .outerjoin(mention_counts, mention_counts.c.corpus_id == Corpus.id)
            .order_by(Corpus.is_active.desc(), Corpus.created_at.asc())
        ).all()
        return [{"id": corpus.id, "title": corpus.title, "description": corpus.description, "active": corpus.is_active,
                 "documents": int(documents or 0), "entities": int(entities or 0), "mentions": int(mentions or 0),
                 "metadata": json.loads(corpus.metadata_json or "{}")} for corpus, documents, entities, mentions in rows]


corpus_service = CorpusService()

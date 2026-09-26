"""Persistent corpus selection used to isolate all BertIndex strategies."""
from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import func, select, update

from app.db.migrations import DEFAULT_CORPUS_ID
from app.db.models import Corpus, Document, Entity, EntityMention
from app.core.config import settings


DEFAULT_NER_GROUPING_THRESHOLD = 85.0


class CorpusService:
    DEFAULT_ID = DEFAULT_CORPUS_ID
    LEXICAL_METHODS = {"bm25", "tfidf"}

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

    def ner_provider(self, db, corpus_id: str) -> str:
        """Return the extractor pinned to a corpus, with an env default."""
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            return settings.ner_provider
        metadata = json.loads(corpus.metadata_json or "{}")
        return str(metadata.get("ner", {}).get("provider") or settings.ner_provider)

    def set_ner_provider(self, db, corpus_id: str, provider: str, model_name: str | None = None) -> Corpus:
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            raise LookupError("Corpus não encontrado.")
        metadata = json.loads(corpus.metadata_json or "{}")
        metadata["ner"] = {
            **metadata.get("ner", {}),
            "provider": provider,
            "model_name": model_name,
        }
        corpus.metadata_json = json.dumps(metadata, ensure_ascii=False)
        return corpus

    def ner_grouping_threshold(self, db, corpus_id: str) -> float:
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            return DEFAULT_NER_GROUPING_THRESHOLD
        metadata = json.loads(corpus.metadata_json or "{}")
        try:
            value = float(metadata.get("ner", {}).get("grouping_threshold", DEFAULT_NER_GROUPING_THRESHOLD))
        except (TypeError, ValueError):
            value = DEFAULT_NER_GROUPING_THRESHOLD
        return min(max(value, 50.0), 100.0)

    def set_ner_grouping_threshold(self, db, corpus_id: str, threshold: float) -> Corpus:
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            raise LookupError("Corpus não encontrado.")
        metadata = json.loads(corpus.metadata_json or "{}")
        ner = dict(metadata.get("ner", {}))
        ner["grouping_threshold"] = min(max(float(threshold), 50.0), 100.0)
        metadata["ner"] = ner
        corpus.metadata_json = json.dumps(metadata, ensure_ascii=False)
        return corpus

    def lexical_method(self, db, corpus_id: str) -> str:
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            return "bm25"
        metadata = json.loads(corpus.metadata_json or "{}")
        method = str(metadata.get("lexical_method", "bm25")).lower()
        return method if method in self.LEXICAL_METHODS else "bm25"

    def set_lexical_method(self, db, corpus_id: str, method: str) -> Corpus:
        method = str(method).lower()
        if method not in self.LEXICAL_METHODS:
            raise ValueError("Método lexical inválido; use 'bm25' ou 'tfidf'.")
        corpus = db.get(Corpus, self.normalize_id(corpus_id))
        if corpus is None:
            raise LookupError("Corpus não encontrado.")
        metadata = json.loads(corpus.metadata_json or "{}")
        metadata["lexical_method"] = method
        corpus.metadata_json = json.dumps(metadata, ensure_ascii=False)
        return corpus


corpus_service = CorpusService()

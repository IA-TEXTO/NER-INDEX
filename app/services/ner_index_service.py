"""Safe rebuilding of the derived NER index for persisted corpora."""

from __future__ import annotations

import asyncio
from collections import defaultdict

from rapidfuzz import fuzz, process
from sqlalchemy import delete, func, select

from app.db.models import Document, Entity, EntityMention
from app.services.entity_normalizer import EntityNormalizer
from app.services.ner_client import NERClient


class _CanonicalEntityRegistry:
    """Canonicalize one corpus without making the NER score depend on confidence.

    ``rapidfuzz.process`` narrows the expensive comparison to the strongest
    textual candidates.  The final decision still uses EntityNormalizer's
    documented similarity calculation and threshold, so this only optimizes
    lookup; it does not introduce a second fuzzy-matching rule.
    """

    def __init__(self, corpus_id: str, normalizer: EntityNormalizer, threshold: float) -> None:
        self.corpus_id = corpus_id
        self.normalizer = normalizer
        self.threshold = threshold
        self.by_exact: dict[tuple[str, str], Entity] = {}
        self.by_type: dict[str, dict[str, Entity]] = defaultdict(dict)

    def get_or_create(self, db, entity_type: str, value: str) -> Entity:
        normalized = self.normalizer.normalize(value)
        key = (entity_type, normalized)
        exact = self.by_exact.get(key)
        if exact is not None:
            return exact

        choices = self.by_type[entity_type]
        best: Entity | None = None
        best_score = -1.0
        # A broad prefilter keeps OCR variants such as a missing initial
        # character eligible, then the canonical normalizer applies 85.
        for candidate_normalized, _, _ in process.extract(
            normalized,
            list(choices),
            scorer=fuzz.WRatio,
            score_cutoff=55,
            limit=12,
        ):
            candidate = choices[candidate_normalized]
            score = self.normalizer.similarity(value, candidate.value)
            if score > best_score or (score == best_score and best is not None and candidate.value < best.value):
                best, best_score = candidate, score

        if best is not None and best_score >= self.threshold:
            self.by_exact[key] = best
            return best

        entity = Entity(
            corpus_id=self.corpus_id,
            type=entity_type,
            value=value,
            normalized_value=normalized,
        )
        db.add(entity)
        db.flush()
        self.by_exact[key] = entity
        choices[normalized] = entity
        return entity


async def rebuild_ner_index_for_corpus(
    db,
    corpus_id: str,
    *,
    provider: str | None = None,
    concurrency: int = 1,
    grouping_threshold: float | None = None,
) -> dict[str, int | str]:
    """Extract all documents before replacing old NER rows.

    If the new model cannot process any document, the existing entity index is
    kept intact. This is important when changing a production corpus model.
    """
    documents = db.execute(
        select(Document).where(Document.corpus_id == corpus_id).order_by(Document.id)
    ).scalars().all()
    selected_provider = provider or NERClient().provider
    if not documents:
        return {"provider": selected_provider, "documents": 0, "ner_documents_processed": 0,
                "ner_documents_failed": 0, "ner_entities": 0, "ner_mentions": 0}

    client = NERClient(selected_provider)
    # Hugging Face owns one GPU model instance; serial model calls avoid VRAM
    # spikes. HTTP remains safely concurrent for the legacy provider.
    workers = 1 if client.model.provider == "huggingface" else max(concurrency, 1)
    semaphore = asyncio.Semaphore(workers)

    async def extract(document: Document):
        async with semaphore:
            try:
                return document, (await client.extract_entities(document.content)), None
            except Exception as exc:  # preserve the current index on failure
                return document, None, f"{type(exc).__name__}: {exc}"

    extracted = await asyncio.gather(*(extract(document) for document in documents))
    errors = [f"{document.external_id}: {error}" for document, _, error in extracted if error]
    if errors:
        preview = "; ".join(errors[:3])
        raise RuntimeError(f"NER não foi aplicado; índice anterior preservado. {preview}")

    document_ids = [document.id for document in documents]
    normalizer = EntityNormalizer()
    threshold = normalizer.DEFAULT_THRESHOLD if grouping_threshold is None else min(max(float(grouping_threshold), 50.0), 100.0)
    entities = _CanonicalEntityRegistry(corpus_id, normalizer, threshold)
    mentions = 0
    try:
        db.execute(delete(EntityMention).where(EntityMention.document_id.in_(document_ids)))
        db.execute(delete(Entity).where(Entity.corpus_id == corpus_id))
        db.flush()
        for document, result, _ in extracted:
            for raw_type, values in (result or {}).get("entidades", {}).items():
                entity_type = str(raw_type).strip().upper()
                for item in values or []:
                    value = str(item.get("entidade") or "").strip()
                    normalized = normalizer.normalize(value)
                    if not value or not normalized:
                        continue
                    entity = entities.get_or_create(db, entity_type, value)
                    for position in item.get("posicoes") or []:
                        start, end = position.get("inicio"), position.get("fim")
                        if start is None or end is None:
                            continue
                        start, end = int(start), int(end)
                        if start < 0 or end <= start or end > len(document.content):
                            continue
                        db.add(EntityMention(
                            document_id=document.id,
                            entity_id=entity.id,
                            start_position=start,
                            end_position=end,
                            confidence=item.get("confianca"),
                            context=document.content[max(0, start - 80):min(len(document.content), end + 80)].strip(),
                        ))
                        mentions += 1
        db.commit()
    except Exception:
        db.rollback()
        raise

    return {
        "provider": selected_provider,
        "documents": len(documents),
        "ner_documents_processed": len(documents),
        "ner_documents_failed": 0,
        "ner_entities": sum(len(values) for values in entities.by_type.values()),
        "ner_mentions": mentions,
        "grouping_threshold": threshold,
        "persisted_entities": int(db.scalar(select(func.count()).select_from(Entity).where(Entity.corpus_id == corpus_id)) or 0),
        "persisted_mentions": int(db.scalar(select(func.count()).select_from(EntityMention).join(Document).where(Document.corpus_id == corpus_id)) or 0),
    }

"""Explainable Bag-of-Entities ranking for the NER index.

The score deliberately does not read ``EntityMention.confidence``.  Model
confidence is useful provenance for extraction, but it is not evidence of a
document being relevant to an entity query.  Ranking instead uses the
entity-query/document correspondence, mention frequency (TF), and collection
frequency (IDF).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from typing import Any, Iterable

from rapidfuzz.fuzz import ratio, token_set_ratio, token_sort_ratio
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Document, Entity, EntityMention
from app.services.bm25_service import BM25Service


class EntityIndexScore:
    """Rank documents in entity space with an auditable TF-IDF-like weight.

    For each query entity, the best entity of the same label in a document is
    selected.  Its contribution is ``similarity * TF * IDF`` where
    ``IDF = log(N / df)``.  The final raw EntityScore is the sum of those
    contributions divided by the number of query entities.  A query can have
    unlabelled fallback terms; in that exceptional case label filtering is not
    possible, while every labelled NER entity is always matched strictly by
    label.
    """

    DEFAULT_MIN_SIMILARITY = 0.90

    @staticmethod
    def fusion_score(entity_score: float) -> float:
        """Map a non-negative raw EntityScore to (0, 1) without top-score ties.

        Dividing by the maximum result of a query makes every top result equal
        to 1.0, even when its raw evidence differs from another query.  This
        monotonic saturation preserves the ranking and never returns 1.0 for
        a finite EntityScore, while providing a bounded scale for hybrid
        fusion with BM25.
        """

        non_negative = max(float(entity_score), 0.0)
        return non_negative / (1.0 + non_negative)

    @staticmethod
    def normalize(value: str | None) -> str:
        """Apply the small, reproducible normalization used only for ranking."""

        decomposed = unicodedata.normalize("NFKD", str(value or ""))
        without_accents = "".join(
            character for character in decomposed if not unicodedata.combining(character)
        )
        without_specials = re.sub(r"[^a-zA-Z0-9\s]", " ", without_accents.lower())
        return re.sub(r"\s+", " ", without_specials).strip()

    @staticmethod
    def normalize_label(label: str | None) -> str | None:
        normalized = str(label or "").strip().upper()
        return normalized or None

    def similarity(self, query_text: str, document_text: str) -> dict[str, Any]:
        """Return a 0..1 entity-text similarity and its transparent components.

        Token-set similarity recognizes harmless connector differences such as
        ``João Silva`` and ``João da Silva``.  Character and token-sort scores
        remain part of the value so a subset alone cannot silently become an
        exact identity.
        """

        query_normalized = self.normalize(query_text)
        document_normalized = self.normalize(document_text)
        if not query_normalized or not document_normalized:
            return {
                "score": 0.0,
                "method": "empty",
                "query_normalized": query_normalized,
                "document_normalized": document_normalized,
            }
        if query_normalized == document_normalized:
            return {
                "score": 1.0,
                "method": "exact",
                "query_normalized": query_normalized,
                "document_normalized": document_normalized,
            }

        character = ratio(query_normalized, document_normalized) / 100.0
        token_sort = token_sort_ratio(query_normalized, document_normalized) / 100.0
        token_set = token_set_ratio(query_normalized, document_normalized) / 100.0
        score = (0.40 * max(character, token_sort)) + (0.60 * token_set)
        return {
            "score": round(score, 6),
            "method": "fuzzy",
            "query_normalized": query_normalized,
            "document_normalized": document_normalized,
            "character_similarity": round(character, 6),
            "token_sort_similarity": round(token_sort, 6),
            "token_set_similarity": round(token_set, 6),
        }

    def score(
        self,
        query_entities: Iterable[dict[str, Any]],
        document_entities: Iterable[dict[str, Any]],
        *,
        total_documents: int,
        min_similarity: float | None = None,
    ) -> dict[str, Any]:
        """Calculate the raw EntityScore for serializable query/document input.

        ``document_frequency`` is required for each indexed document entity.
        It is the number of distinct documents containing the entity, not its
        mention count.  ``confidence`` is intentionally ignored even if it is
        present in either input object.
        """

        threshold = self.DEFAULT_MIN_SIMILARITY if min_similarity is None else min_similarity
        threshold = min(max(float(threshold), 0.0), 1.0)
        prepared_query = [self._prepare_entity(item) for item in query_entities]
        prepared_query = [item for item in prepared_query if item["text"]]
        prepared_document = [self._prepare_entity(item) for item in document_entities]
        prepared_document = [item for item in prepared_document if item["text"]]

        explanations: list[dict[str, Any]] = []
        total_weight = 0.0
        for query_entity in prepared_query:
            best_match: dict[str, Any] | None = None
            for document_entity in prepared_document:
                if (
                    query_entity["label"] is not None
                    and document_entity["label"] != query_entity["label"]
                ):
                    continue
                similarity = self.similarity(query_entity["text"], document_entity["text"])
                if similarity["score"] < threshold:
                    continue
                frequency = max(int(document_entity.get("frequency") or 0), 0)
                document_frequency = max(int(document_entity.get("document_frequency") or 0), 0)
                idf = (
                    math.log(total_documents / document_frequency)
                    if total_documents > 0 and document_frequency > 0
                    else 0.0
                )
                weight = similarity["score"] * frequency * idf
                candidate = {
                    "query_entity": self._public_entity(query_entity),
                    "document_entity": self._public_entity(document_entity),
                    "matched": True,
                    "match_type": similarity["method"],
                    "similarity_score": round(similarity["score"], 6),
                    "tf": frequency,
                    "document_frequency": document_frequency,
                    "idf": round(idf, 6),
                    "entity_weight": round(weight, 6),
                }
                if best_match is None or weight > best_match["entity_weight"]:
                    best_match = candidate

            if best_match is None:
                explanations.append(
                    {
                        "query_entity": self._public_entity(query_entity),
                        "matched": False,
                        "similarity_score": 0.0,
                        "tf": 0,
                        "idf": 0.0,
                        "entity_weight": 0.0,
                        "reason": "no_same_label_entity_above_similarity_threshold",
                    }
                )
            else:
                explanations.append(best_match)
                total_weight += best_match["entity_weight"]

        query_count = len(prepared_query)
        entity_score = total_weight / query_count if query_count else 0.0
        return {
            "entity_score": round(entity_score, 6),
            "sum_entity_weight": round(total_weight, 6),
            "query_entity_count": query_count,
            "matched_entity_count": sum(1 for item in explanations if item["matched"]),
            "min_similarity": threshold,
            "matches": explanations,
            "formula": "EntityScore = sum(similarity_score * tf * idf) / query_entity_count",
            "idf_formula": "idf = log(total_documents / document_frequency)",
        }

    def search_db(
        self,
        db: Session,
        query_entities: Iterable[dict[str, Any]],
        *,
        query_text: str = "",
        min_similarity: float | None = None,
        corpus_id: str = "default",
    ) -> dict[str, Any]:
        """Score all documents matching query entities stored in PostgreSQL.

        The database supplies TF via ``COUNT(entity_mentions.id)`` and IDF's
        document frequency via ``COUNT(DISTINCT document_id)``.  It never
        selects or reads the NER confidence column.
        """

        threshold = self.DEFAULT_MIN_SIMILARITY if min_similarity is None else min_similarity
        threshold = min(max(float(threshold), 0.0), 1.0)
        prepared_query = [self._prepare_entity(item) for item in query_entities]
        prepared_query = [item for item in prepared_query if item["text"]]
        corpus_size = int(db.scalar(
            select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)
        ) or 0)
        candidates = db.execute(select(Entity).where(Entity.corpus_id == corpus_id)).scalars().all()

        query_candidates: dict[int, list[dict[str, Any]]] = defaultdict(list)
        lookup_explanations: list[dict[str, Any]] = []
        for query_position, query_entity in enumerate(prepared_query):
            matches: list[dict[str, Any]] = []
            for candidate in candidates:
                candidate_label = self.normalize_label(candidate.type)
                if query_entity["label"] is not None and candidate_label != query_entity["label"]:
                    continue
                similarity = self.similarity(query_entity["text"], candidate.value)
                if similarity["score"] < threshold:
                    continue
                match = {
                    "entity_id": candidate.id,
                    "text": candidate.value,
                    "label": candidate_label,
                    "similarity_score": similarity["score"],
                    "match_type": similarity["method"],
                }
                matches.append(match)
                query_candidates[query_position].append(match)
            matches.sort(key=lambda item: (-item["similarity_score"], item["text"]))
            lookup_explanations.append(
                {
                    "query_entity": self._public_entity(query_entity),
                    "matches": matches[:10],
                }
            )

        candidate_ids = {
            match["entity_id"]
            for matches in query_candidates.values()
            for match in matches
        }
        if not candidate_ids or corpus_size == 0:
            return {
                "documents": [],
                "query_entities": [self._public_entity(item) for item in prepared_query],
                "lookup_explanations": lookup_explanations,
                "corpus_size": corpus_size,
                "min_similarity": threshold,
                "score_normalization": "entity_score / (1 + entity_score)",
            }

        document_frequency_rows = db.execute(
            select(
                EntityMention.entity_id,
                func.count(func.distinct(EntityMention.document_id)),
            )
            .join(Document, Document.id == EntityMention.document_id)
            .where(EntityMention.entity_id.in_(candidate_ids), Document.corpus_id == corpus_id)
            .group_by(EntityMention.entity_id)
        ).all()
        document_frequencies = {entity_id: int(value) for entity_id, value in document_frequency_rows}

        mention_frequency_rows = db.execute(
            select(
                EntityMention.document_id,
                EntityMention.entity_id,
                func.count(EntityMention.id),
            )
            .join(Document, Document.id == EntityMention.document_id)
            .where(EntityMention.entity_id.in_(candidate_ids), Document.corpus_id == corpus_id)
            .group_by(EntityMention.document_id, EntityMention.entity_id)
        ).all()
        by_document: dict[int, dict[int, int]] = defaultdict(dict)
        for document_id, entity_id, frequency in mention_frequency_rows:
            by_document[document_id][entity_id] = int(frequency)

        entities_by_id = {candidate.id: candidate for candidate in candidates}
        documents = db.execute(
            select(Document).where(Document.id.in_(by_document.keys()), Document.corpus_id == corpus_id)
        ).scalars().all()

        results: list[dict[str, Any]] = []
        for document in documents:
            indexed_entities = []
            for entity_id, frequency in by_document[document.id].items():
                entity = entities_by_id[entity_id]
                indexed_entities.append(
                    {
                        "entity_id": entity_id,
                        "text": entity.value,
                        "label": self.normalize_label(entity.type),
                        "frequency": frequency,
                        "document_frequency": document_frequencies.get(entity_id, 0),
                    }
                )
            explanation = self.score(
                prepared_query,
                indexed_entities,
                total_documents=corpus_size,
                min_similarity=threshold,
            )
            evidence = [
                {
                    "id": match["document_entity"].get("entity_id"),
                    "type": match["document_entity"]["label"],
                    "value": match["document_entity"]["text"],
                    "match_score": round(match["similarity_score"] * 100, 2),
                    "method": match["match_type"],
                    "frequency": match["tf"],
                    "idf": match["idf"],
                    "entity_weight": match["entity_weight"],
                }
                for match in explanation["matches"]
                if match["matched"]
            ]
            results.append(
                {
                    "id": document.external_id,
                    "title": document.title,
                    "snippet": BM25Service.build_snippet(document.content, query_text),
                    # The raw score follows the requested formula exactly.
                    "entity_score": explanation["entity_score"],
                    "entity_score_explanation": explanation,
                    "matched_entities": evidence,
                    "source": "ner",
                }
            )

        for item in results:
            # Score fusion needs a comparable 0..1 scale; retain entity_score
            # above for a scientific/auditable report of the raw formula.
            item["score"] = round(self.fusion_score(item["entity_score"]), 6)
        results.sort(key=lambda item: (-item["score"], -item["entity_score"], str(item["id"])))
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank

        return {
            "documents": results,
            "query_entities": [self._public_entity(item) for item in prepared_query],
            "lookup_explanations": lookup_explanations,
            "corpus_size": corpus_size,
            "min_similarity": threshold,
            "score_normalization": "entity_score / (1 + entity_score)",
        }

    def _prepare_entity(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "entity_id": item.get("entity_id") or item.get("id"),
            "text": str(item.get("text") or item.get("value") or item.get("entidade") or "").strip(),
            "label": self.normalize_label(item.get("label") or item.get("type")),
            "frequency": item.get("frequency", 0),
            "document_frequency": item.get("document_frequency", 0),
        }

    @staticmethod
    def _public_entity(entity: dict[str, Any]) -> dict[str, Any]:
        result = {"text": entity["text"], "label": entity["label"]}
        if entity.get("entity_id") is not None:
            result["entity_id"] = entity["entity_id"]
        return result


entity_index_score = EntityIndexScore()

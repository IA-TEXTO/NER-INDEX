"""Explainable fusion of the independent NER and TF-IDF rankings."""

from __future__ import annotations

from typing import Any, Iterable


class HybridSearchService:
    """Combine normalized source scores while preserving their evidence."""

    @staticmethod
    def fuse(
        tfidf_results: Iterable[dict[str, Any]],
        ner_results: Iterable[dict[str, Any]],
        *,
        top_k: int = 10,
        tfidf_weight: float = 0.6,
        ner_weight: float = 0.4,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []

        active_weight = tfidf_weight + ner_weight
        if active_weight <= 0:
            return []

        normalized_tfidf_weight = tfidf_weight / active_weight
        normalized_ner_weight = ner_weight / active_weight

        by_document: dict[str, dict[str, Any]] = {}

        for result in tfidf_results:
            document_id = str(result["document_id"])
            by_document.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": result.get("title"),
                    "tfidf_score": 0.0,
                    "ner_score": 0.0,
                    "matched_entities": [],
                    "tfidf_rank": None,
                    "ner_rank": None,
                    "snippet": None,
                },
            )
            by_document[document_id].update(
                {
                    "title": result.get("title"),
                    "tfidf_score": float(result.get("score", 0.0)),
                    "tfidf_rank": result.get("rank"),
                    "snippet": result.get("snippet"),
                }
            )

        for result in ner_results:
            document_id = str(result["id"])
            by_document.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": result.get("title"),
                    "tfidf_score": 0.0,
                    "ner_score": 0.0,
                    "matched_entities": [],
                    "tfidf_rank": None,
                    "ner_rank": None,
                    "snippet": None,
                },
            )
            by_document[document_id].update(
                {
                    "title": result.get("title"),
                    "ner_score": float(result.get("score", 0.0)),
                    "ner_rank": result.get("rank"),
                    "matched_entities": result.get("matched_entities", []),
                    "snippet": result.get("snippet") or by_document[document_id].get("snippet"),
                }
            )

        ranked = []
        for item in by_document.values():
            tfidf_contribution = normalized_tfidf_weight * item["tfidf_score"]
            ner_contribution = normalized_ner_weight * item["ner_score"]
            weighted_score = tfidf_contribution + ner_contribution
            item["score"] = round(tfidf_contribution + ner_contribution, 4)
            item["tfidf_contribution"] = round(tfidf_contribution, 4)
            item["ner_contribution"] = round(ner_contribution, 4)
            item["source"] = (
                "both"
                if item["tfidf_score"] > 0 and item["ner_score"] > 0
                else "tfidf"
                if item["tfidf_score"] > 0
                else "ner"
            )
            item["explanation"] = {
                "tfidf": (
                    f'{normalized_tfidf_weight:.2f} × '
                    f'{item["tfidf_score"]:.4f}'
                ),
                "ner": (
                    f'{normalized_ner_weight:.2f} × '
                    f'{item["ner_score"]:.4f}'
                ),
            }
            # Keep the unrounded value for ranking. The tie-break must not
            # reintroduce a disabled source (for example TF-IDF when its
            # weight is zero), otherwise changing weights can appear to have
            # no effect on the returned order.
            item["_weighted_score"] = weighted_score
            ranked.append(item)

        ranked.sort(
            key=lambda item: (
                -item["_weighted_score"],
                item["document_id"],
            )
        )

        for rank, item in enumerate(ranked[:top_k], start=1):
            item["rank"] = rank
            item.pop("_weighted_score", None)

        return ranked[:top_k]


hybrid_search_service = HybridSearchService()

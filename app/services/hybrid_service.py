"""Explainable fusion of the independent NER and BM25 rankings."""

from __future__ import annotations

from typing import Any, Iterable


class HybridSearchService:
    """Combine normalized source scores while preserving their evidence."""

    @staticmethod
    def fuse(
        bm25_results: Iterable[dict[str, Any]],
        ner_results: Iterable[dict[str, Any]],
        *,
        top_k: int = 10,
        bm25_weight: float = 0.6,
        ner_weight: float = 0.4,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []

        active_weight = bm25_weight + ner_weight
        if active_weight <= 0:
            return []

        normalized_bm25_weight = bm25_weight / active_weight
        normalized_ner_weight = ner_weight / active_weight

        by_document: dict[str, dict[str, Any]] = {}

        # A zero weight disables the source completely. In particular, its
        # zero-valued candidates must not fill the ranking when the other
        # source has fewer results; otherwise the 1.0/0.0 sweep point would
        # not be equivalent to the standalone method.
        for result in bm25_results if bm25_weight > 0 else ():
            document_id = str(result["document_id"])
            by_document.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": result.get("title"),
                    "bm25_score": 0.0,
                    "bm25_raw_score": 0.0,
                    "ner_score": 0.0,
                    "entity_score": 0.0,
                    "entity_score_explanation": None,
                    "matched_entities": [],
                    "bm25_rank": None,
                    "ner_rank": None,
                    "snippet": None,
                },
            )
            by_document[document_id].update(
                {
                    "title": result.get("title"),
                    "bm25_score": float(result.get("score", 0.0)),
                    "bm25_raw_score": float(result.get("bm25_score", 0.0)),
                    "bm25_rank": result.get("rank"),
                    "snippet": result.get("snippet"),
                }
            )

        for result in ner_results if ner_weight > 0 else ():
            document_id = str(result["id"])
            by_document.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": result.get("title"),
                    "bm25_score": 0.0,
                    "bm25_raw_score": 0.0,
                    "ner_score": 0.0,
                    "entity_score": 0.0,
                    "entity_score_explanation": None,
                    "matched_entities": [],
                    "bm25_rank": None,
                    "ner_rank": None,
                    "snippet": None,
                },
            )
            by_document[document_id].update(
                {
                    "title": result.get("title"),
                    "ner_score": float(result.get("score", 0.0)),
                    "entity_score": float(result.get("entity_score", 0.0)),
                    "entity_score_explanation": result.get("entity_score_explanation"),
                    "ner_rank": result.get("rank"),
                    "matched_entities": result.get("matched_entities", []),
                    "snippet": result.get("snippet") or by_document[document_id].get("snippet"),
                }
            )

        ranked = []
        for item in by_document.values():
            bm25_contribution = normalized_bm25_weight * item["bm25_score"]
            ner_contribution = normalized_ner_weight * item["ner_score"]
            weighted_score = bm25_contribution + ner_contribution
            item["score"] = round(bm25_contribution + ner_contribution, 4)
            item["bm25_contribution"] = round(bm25_contribution, 4)
            item["ner_contribution"] = round(ner_contribution, 4)
            item["source"] = (
                "both"
                if item["bm25_score"] > 0 and item["ner_score"] > 0
                else "bm25"
                if item["bm25_score"] > 0
                else "ner"
            )
            item["explanation"] = {
                "bm25": (
                    f'{normalized_bm25_weight:.2f} × '
                    f'{item["bm25_score"]:.4f}'
                ),
                "ner": (
                    f'{normalized_ner_weight:.2f} × '
                    f'{item["ner_score"]:.4f}'
                ),
            }
            # Keep the unrounded value for ranking. The tie-break must not
            # reintroduce a disabled source (for example BM25 when its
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

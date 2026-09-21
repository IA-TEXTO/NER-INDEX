#!/usr/bin/env python3
"""Run a reproducible JurisTCU retrieval benchmark inside the API container."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from app.services.embedding_service import embedding_service
from app.services.evaluation_service import evaluate_ranking
from app.services.entity_normalizer import EntityNormalizer
from app.services.hybrid_service import hybrid_search_service
from app.services.ner_query_service import extract_query_terms
from app.services.tfidf_service import TfidfService, tfidf_service

METHODS = ("ner", "tfidf", "hybrid", "embeddings")
DEFAULT_KS = (1, 3, 5, 10)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_benchmark(source_dir: Path) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    query_path = source_dir / "queries.csv"
    qrel_path = source_dir / "qrels.csv"
    # Keep compatibility with the original JurisTCU files as well as the
    # normalized datasets used by Quati and DBpedia-Entity.
    if not query_path.exists():
        query_path = source_dir / "query.csv"
    if not qrel_path.exists():
        qrel_path = source_dir / "qrel.csv"
    queries = {row["ID"]: row["TEXT"] for row in _read_csv(query_path)}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in _read_csv(qrel_path):
        query_id = row["QUERY_ID"]
        document_id = row["DOC_ID"]
        score = int(row["SCORE"])
        qrels[query_id][document_id] = max(score, qrels[query_id].get(document_id, 0))
    return queries, dict(qrels)


def _ndcg_at_k(retrieved: list[str], qrels: dict[str, int], k: int) -> float:
    def gain(score: int) -> float:
        return (2.0**score) - 1.0

    dcg = sum(
        gain(qrels.get(document_id, 0)) / math.log2(rank + 2)
        for rank, document_id in enumerate(retrieved[:k])
    )
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum(gain(score) / math.log2(rank + 2) for rank, score in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


async def _extract_query_entities(query: str) -> tuple[list[str], str | None]:
    return await extract_query_terms(query)


def _ner_search(db, query: str, top_k: int) -> tuple[list[dict[str, Any]], str | None]:
    terms, error = asyncio.run(_extract_query_entities(query))
    normalizer = EntityNormalizer()
    candidates = db.execute(select(Entity)).scalars().all()
    requested: set[int] = set()
    scores: dict[int, float] = {}
    evidence: dict[int, dict[str, Any]] = {}

    for term in terms:
        if not normalizer._is_valid(term):
            continue
        normalized = normalizer.normalize(term)
        for candidate in candidates:
            if not normalizer._is_valid(candidate.value):
                continue
            if candidate.normalized_value == normalized:
                score = 100.0
                method = "exact"
            else:
                details = normalizer.similarity_details(term, candidate.value)
                score = float(details["score"])
                method = details["method"]
                current_tokens = normalizer._tokens(term)
                candidate_tokens = normalizer._tokens(candidate.value)
                if (
                    len(current_tokens) == 1
                    and len(candidate_tokens) == 1
                    and score < 95
                ):
                    continue
                if method in {"token_truncation", "truncation"} and (
                    len(current_tokens) < 2 or len(candidate_tokens) < 2
                ):
                    continue
                if score < 90:
                    continue
            requested.add(candidate.id)
            scores[candidate.id] = max(scores.get(candidate.id, 0.0), score)
            evidence[candidate.id] = {
                "id": candidate.id,
                "type": candidate.type,
                "value": candidate.value,
                "match_score": round(score, 2),
                "method": method,
            }

    if not requested:
        return [], error

    mention_rows = db.execute(
        select(EntityMention.document_id, EntityMention.entity_id).where(
            EntityMention.entity_id.in_(requested)
        )
    ).all()
    document_entities: dict[int, set[int]] = defaultdict(set)
    for document_id, entity_id in mention_rows:
        document_entities[document_id].add(entity_id)

    documents = db.execute(
        select(Document).where(Document.id.in_(document_entities))
    ).scalars().all()
    requested_count = max(len(requested), 1)
    results = []
    for document in documents:
        matched = document_entities.get(document.id, set())
        coverage = len(matched) / requested_count
        quality = sum(scores.get(entity_id, 0.0) for entity_id in matched)
        ner_score = round((0.7 * quality / (100.0 * requested_count)) + (0.3 * coverage), 4)
        results.append(
            {
                "id": document.external_id,
                "title": document.title,
                "score": ner_score,
                "matched_entities": [
                    evidence[entity_id] for entity_id in sorted(matched) if entity_id in evidence
                ],
                "snippet": TfidfService.build_snippet(document.content, query),
            }
        )
    results.sort(key=lambda item: (-item["score"], str(item["id"])))
    for rank, result in enumerate(results[:top_k], start=1):
        result["rank"] = rank
    return results[:top_k], error


def _result_ids(results: list[dict[str, Any]], method: str) -> list[str]:
    if method == "ner":
        return [str(result["id"]) for result in results]
    return [str(result["document_id"]) for result in results]


def _filter_to_pool(
    results: list[dict[str, Any]],
    candidate_ids: set[str],
    method: str,
) -> list[dict[str, Any]]:
    filtered = [
        result
        for result in results
        if str(result["id"] if method == "ner" else result["document_id"]) in candidate_ids
    ]
    for rank, result in enumerate(filtered, start=1):
        result["rank"] = rank
    return filtered


def run_benchmark(source_dir: Path, output_dir: Path, *, top_k: int = 10) -> dict[str, Any]:
    queries, qrels = _load_benchmark(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = source_dir / "import_metadata.json"
    import_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    candidate_ids = set(import_metadata.get("ner_document_ids") or [])
    if not candidate_ids:
        candidate_ids = {
            document_id
            for query_rels in qrels.values()
            for document_id in query_rels
        }
    db = SessionLocal()
    per_query: list[dict[str, Any]] = []
    method_metrics: dict[str, dict[str, dict[str, float]]] = {
        method: {
            str(k): {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "f1_at_k": 0.0,
                "ndcg_at_k": 0.0,
            }
            for k in DEFAULT_KS
        }
        for method in METHODS
    }
    method_counts = {method: 0 for method in METHODS}
    ner_query_errors = 0

    try:
        ner_mentions = db.scalar(select(EntityMention.id).limit(1)) is not None
        for query_id, query in queries.items():
            graded_qrels = qrels.get(query_id, {})
            relevant = [doc_id for doc_id, score in graded_qrels.items() if score >= 1]

            pool_size = max(len(candidate_ids), top_k)
            tfidf_results = _filter_to_pool(
                tfidf_service.search_db(db, query, top_k=pool_size, min_score=0.0),
                candidate_ids,
                "tfidf",
            )[:top_k]
            embedding_results = _filter_to_pool(
                embedding_service.search_db(db, query, top_k=pool_size, min_score=-1.0),
                candidate_ids,
                "embeddings",
            )[:top_k]
            ner_results, ner_error = _ner_search(db, query, top_k)
            if ner_error:
                ner_query_errors += 1
            hybrid_results = hybrid_search_service.fuse(
                tfidf_results,
                ner_results,
                top_k=top_k,
                tfidf_weight=0.5,
                ner_weight=0.5,
            )
            result_sets = {
                "ner": ner_results,
                "tfidf": tfidf_results,
                "hybrid": hybrid_results,
                "embeddings": embedding_results,
            }

            row: dict[str, Any] = {
                "query_id": query_id,
                "query": query,
                "relevant_documents": len(relevant),
            }
            for method, results in result_sets.items():
                ids = _result_ids(results, method)
                row[f"{method}_results"] = ids
                row[f"{method}_top_score"] = results[0].get("score", 0.0) if results else 0.0
                for k in DEFAULT_KS:
                    metrics = evaluate_ranking(ids, relevant, k)
                    graded_ndcg = _ndcg_at_k(ids, graded_qrels, k)
                    row[f"{method}_precision_at_{k}"] = metrics["precision_at_k"]
                    row[f"{method}_recall_at_{k}"] = metrics["recall_at_k"]
                    row[f"{method}_f1_at_{k}"] = metrics["f1_at_k"]
                    row[f"{method}_ndcg_at_{k}"] = round(graded_ndcg, 6)
                    for metric in ("precision_at_k", "recall_at_k", "f1_at_k"):
                        method_metrics[method][str(k)][metric] += metrics[metric]
                    method_metrics[method][str(k)]["ndcg_at_k"] += graded_ndcg
                method_counts[method] += 1
            per_query.append(row)

        for method in METHODS:
            count = max(method_counts[method], 1)
            for k in DEFAULT_KS:
                for metric in method_metrics[method][str(k)]:
                    method_metrics[method][str(k)][metric] = round(
                        method_metrics[method][str(k)][metric] / count, 6
                    )

        report = {
            "benchmark": import_metadata.get("dataset", source_dir.name),
            "dataset_id": import_metadata.get("dataset", source_dir.name),
            "dataset_revision": "normalized-local",
            "run_date": str(date.today()),
            "queries": len(queries),
            "qrels": sum(len(items) for items in qrels.values()),
            "candidate_pool_size": len(candidate_ids),
            "candidate_pool_definition": (
                "Documents with at least one persisted NER mention; the same pool was used "
                "for NER, TF-IDF, Hybrid and embeddings."
            ),
            "relevance_definition": (
                "SCORE >= 1 is relevant; SCORE 0 is non-relevant; "
                "unjudged documents are treated as non-relevant for P@K."
            ),
            "strict_definition": (
                "SCORE >= 3 is the strict relevance level when present; graded nDCG keeps "
                "the original qrel score."
            ),
            "top_k": top_k,
            "ks": [1, 3, 5, 10],
            "ner_index_has_mentions": bool(ner_mentions),
            "ner_query_errors": ner_query_errors,
            "ner_comparable": bool(ner_mentions and ner_query_errors == 0),
            "hybrid_interpretation": (
                "Hybrid uses alpha=0.5 and beta=0.5 and keeps the scores and "
                "evidence of both indexes."
            ),
            "import": import_metadata,
            "metrics": method_metrics,
            "per_query": per_query,
        }
        (output_dir / "benchmark_results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        with (output_dir / "per_query.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            fields = ["query_id", "query", "relevant_documents"]
            for method in METHODS:
                fields.extend(
                    [f"{method}_top_score"]
                    + [f"{method}_precision_at_{k}" for k in DEFAULT_KS]
                    + [f"{method}_recall_at_{k}" for k in DEFAULT_KS]
                    + [f"{method}_f1_at_{k}" for k in DEFAULT_KS]
                )
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in per_query:
                writer.writerow({field: row.get(field, "") for field in fields})

        with (output_dir / "summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["method", "k", "precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k"]
            )
            for method in METHODS:
                for k in DEFAULT_KS:
                    values = method_metrics[method][str(k)]
                    writer.writerow(
                        [
                            method,
                            k,
                            values["precision_at_k"],
                            values["recall_at_k"],
                            values["f1_at_k"],
                            values["ndcg_at_k"],
                        ]
                    )

        return report
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/benchmarks/juristcu"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    report = run_benchmark(args.source_dir, args.output_dir, top_k=args.top_k)
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

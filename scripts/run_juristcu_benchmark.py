#!/usr/bin/env python3
"""Run a reproducible JurisTCU retrieval benchmark inside the API container."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import shutil
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from app.services.embedding_service import get_embedding_service
from app.services.evaluation_service import evaluate_ranking, restrict_qrels_to_pool
from app.services.entity_index_score import entity_index_score
from app.services.hybrid_service import hybrid_search_service
from app.services.ner_query_service import extract_query_entities
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service

METHODS = ("ner", "bm25", "hybrid", "embeddings")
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


async def _extract_query_entities(query: str) -> tuple[list[dict[str, str | None]], str | None]:
    return await extract_query_entities(query)


def _ner_search(db, query: str, top_k: int, corpus_id: str) -> tuple[list[dict[str, Any]], str | None]:
    query_entities, error = asyncio.run(_extract_query_entities(query))
    result = entity_index_score.search_db(
        db,
        query_entities,
        query_text=query,
        min_similarity=0.85,
        corpus_id=corpus_id,
    )
    return result["documents"][:top_k], error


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
    source_candidate_ids = set(import_metadata.get("ner_document_ids") or [])
    if not source_candidate_ids:
        source_candidate_ids = {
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
    evaluable_query_count = 0

    try:
        corpus_id = str(import_metadata.get("corpus_id") or corpus_service.active_id(db))
        bm25_service = get_bm25_service(corpus_id)
        embedding_service = get_embedding_service(corpus_id)
        bm25_stats = bm25_service.status()
        import_metadata.pop("tfidf", None)
        import_metadata["bm25"] = bm25_stats
        import_metadata["lexical_method"] = "BM25 Okapi (k1=1.5, b=0.75; unigramas + bigramas)"
        ner_mentions = db.scalar(select(EntityMention.id).join(Document).where(Document.corpus_id == corpus_id).limit(1)) is not None
        corpus_size = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)) or 0)
        # The common pool must reflect the NER index actually evaluated. A
        # reindex can change coverage, so stale IDs from an earlier importer
        # would otherwise make Precision@K non-reproducible.
        candidate_ids = set(str(value) for value in db.execute(
            select(Document.external_id)
            .join(EntityMention, EntityMention.document_id == Document.id)
            .where(Document.corpus_id == corpus_id)
            .distinct()
        ).scalars()) or source_candidate_ids
        import_metadata.update({
            "corpus_id": corpus_id,
            "candidate_documents": len(candidate_ids),
            "ner_document_ids": sorted(candidate_ids),
            "ner_entities": int(db.scalar(select(func.count()).select_from(Entity).where(Entity.corpus_id == corpus_id)) or 0),
            "ner_mentions": int(db.scalar(select(func.count()).select_from(EntityMention).join(Document).where(Document.corpus_id == corpus_id)) or 0),
            "ner_documents_processed": corpus_size,
            "ner_documents_failed": 0,
            "ner_grouping_threshold": corpus_service.ner_grouping_threshold(db, corpus_id),
            "ner_wordpiece_reconstruction": True,
        })
        for query_id, query in queries.items():
            graded_qrels = qrels.get(query_id, {})
            pool_qrels = restrict_qrels_to_pool(graded_qrels, candidate_ids)
            relevant = [doc_id for doc_id, score in pool_qrels.items() if score >= 1]
            evaluable = bool(relevant)
            if evaluable:
                evaluable_query_count += 1

            pool_size = max(corpus_size, len(candidate_ids), top_k)
            bm25_results = _filter_to_pool(
                bm25_service.search_db(db, query, top_k=pool_size, min_score=0.0, corpus_id=corpus_id),
                candidate_ids,
                "bm25",
            )
            embedding_results = _filter_to_pool(
                embedding_service.search_db(db, query, top_k=pool_size, min_score=-1.0, corpus_id=corpus_id),
                candidate_ids,
                "embeddings",
            )
            ner_results, ner_error = _ner_search(db, query, pool_size, corpus_id)
            if ner_error:
                ner_query_errors += 1
            hybrid_results = hybrid_search_service.fuse(
                bm25_results,
                ner_results,
                top_k=top_k,
                bm25_weight=0.5,
                ner_weight=0.5,
            )
            result_sets = {
                "ner": ner_results,
                "bm25": bm25_results,
                "hybrid": hybrid_results,
                "embeddings": embedding_results,
            }

            row: dict[str, Any] = {
                "query_id": query_id,
                "query": query,
                "relevant_documents": len(relevant),
                "relevant_documents_all_qrels": sum(score >= 1 for score in graded_qrels.values()),
                "evaluable_in_common_pool": evaluable,
            }
            for method, results in result_sets.items():
                ids = _result_ids(results, method)
                row[f"{method}_results"] = ids
                row[f"{method}_top_score"] = results[0].get("score", 0.0) if results else 0.0
                if not evaluable:
                    for k in DEFAULT_KS:
                        for metric in ("precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k"):
                            row[f"{method}_{metric}_{k}"] = None
                    continue
                for k in DEFAULT_KS:
                    metrics = evaluate_ranking(ids, relevant, k)
                    graded_ndcg = _ndcg_at_k(ids, pool_qrels, k)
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

        # The services lazy-load their persisted metadata. Read status after
        # the query loop so the archived report records the real index shape.
        import_metadata["bm25"] = bm25_service.status()
        import_metadata["embeddings"] = embedding_service.status()

        report = {
            "benchmark": import_metadata.get("dataset", source_dir.name),
            "dataset_id": import_metadata.get("dataset", source_dir.name),
            "dataset_revision": "normalized-local",
            "run_date": str(date.today()),
            "queries": len(queries),
            "evaluation_queries_with_relevant_documents_in_pool": evaluable_query_count,
            "qrels": sum(len(items) for items in qrels.values()),
            "candidate_pool_size": len(candidate_ids),
            "candidate_pool_definition": (
                "Documents with at least one persisted NER mention; the same pool was used "
                "for NER, BM25, Hybrid and embeddings."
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
            "ner_scoring": {
                "name": "EntityIndexScore",
                "formula": "sum(similarity_score * tf * idf) / query_entity_count",
                "idf_formula": "log(total_documents / document_frequency)",
                "min_similarity": 0.85,
                "label_policy": "Strict same-label matching when the query NER supplies a label.",
                "uses_ner_confidence": False,
                "hybrid_score_scale": "EntityScore / (1 + EntityScore), a monotonic saturation that never assigns 1.0 to a finite score.",
            },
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
        (output_dir / "import_metadata.json").write_text(
            json.dumps(import_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for filename in ("queries.csv", "qrels.csv", "selection_manifest.json"):
            source_file = source_dir / filename
            if source_file.exists():
                shutil.copy2(source_file, output_dir / filename)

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

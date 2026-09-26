#!/usr/bin/env python3
"""Evaluate explainable NER/BM25 hybrid weights on a normalized corpus."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import Document, EntityMention
from app.services.hybrid_service import hybrid_search_service
from app.services.evaluation_service import evaluate_ranking, restrict_qrels_to_pool
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service
from scripts.run_juristcu_benchmark import (
    DEFAULT_KS,
    _filter_to_pool,
    _load_benchmark,
    _ndcg_at_k,
    _ner_search,
    _result_ids,
)


def _evaluate(ids: list[str], qrels: dict[str, int], k: int) -> dict[str, float]:
    relevant = [doc_id for doc_id, score in qrels.items() if score >= 1]
    metrics = evaluate_ranking(ids, relevant, k)
    return {
        "precision_at_k": metrics["precision_at_k"],
        "recall_at_k": metrics["recall_at_k"],
        "f1_at_k": metrics["f1_at_k"],
        "ndcg_at_k": round(_ndcg_at_k(ids, qrels, k), 6),
    }


def run_sweep(
    source_dir: Path,
    output_dir: Path,
    *,
    top_k: int = 10,
    step: float = 0.1,
) -> dict[str, Any]:
    queries, qrels = _load_benchmark(source_dir)
    metadata = json.loads((source_dir / "import_metadata.json").read_text(encoding="utf-8"))
    source_candidate_ids = set(str(value) for value in metadata.get("ner_document_ids", []))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Query scores are computed once per method. The sweep changes only the
    # fusion weights, so this avoids accidental differences between settings.
    db = SessionLocal()
    query_cache: dict[str, dict[str, Any]] = {}
    ner_errors = 0
    try:
        corpus_id = str(metadata.get("corpus_id") or corpus_service.active_id(db))
        bm25_service = get_bm25_service(corpus_id)
        corpus_size = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)) or 0)
        if db.scalar(select(EntityMention.id).join(Document).where(Document.corpus_id == corpus_id).limit(1)) is None:
            raise RuntimeError("O índice NER está vazio; não há pool comparável.")
        candidate_ids = set(str(value) for value in db.execute(
            select(Document.external_id)
            .join(EntityMention, EntityMention.document_id == Document.id)
            .where(Document.corpus_id == corpus_id)
            .distinct()
        ).scalars()) or source_candidate_ids
        if not candidate_ids:
            raise RuntimeError("Não há documentos com menções NER no pool do experimento.")
        for query_id, query in queries.items():
            pool_size = max(corpus_size, len(candidate_ids), top_k)
            bm25_results = _filter_to_pool(
                bm25_service.search_db(db, query, top_k=pool_size, min_score=0.0, corpus_id=corpus_id),
                candidate_ids,
                "bm25",
            )
            ner_results, ner_error = _ner_search(db, query, pool_size, corpus_id)
            if ner_error:
                ner_errors += 1
            query_cache[query_id] = {
                "query": query,
                "qrels": restrict_qrels_to_pool(qrels.get(query_id, {}), candidate_ids),
                "bm25": bm25_results,
                "ner": ner_results,
            }
            query_cache[query_id]["evaluable"] = any(
                score >= 1 for score in query_cache[query_id]["qrels"].values()
            )
    finally:
        db.close()

    weights: list[dict[str, Any]] = []
    alpha = 0.0
    while alpha <= 1.0 + 1e-9:
        ner_weight = round(min(alpha, 1.0), 10)
        bm25_weight = round(1.0 - ner_weight, 10)
        totals = {
            str(k): {metric: 0.0 for metric in ("precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k")}
            for k in DEFAULT_KS
        }
        per_query = []
        for query_id, cached in query_cache.items():
            row = {"query_id": query_id, "query": cached["query"]}
            if not cached["evaluable"]:
                row["evaluable_in_common_pool"] = False
                for k in DEFAULT_KS:
                    for metric in totals[str(k)]:
                        row[f"{metric}_{k}"] = None
                per_query.append(row)
                continue
            fused = hybrid_search_service.fuse(
                cached["bm25"],
                cached["ner"],
                top_k=top_k,
                bm25_weight=bm25_weight,
                ner_weight=ner_weight,
            )
            ids = _result_ids(fused, "hybrid")
            row["evaluable_in_common_pool"] = True
            for k in DEFAULT_KS:
                metrics = _evaluate(ids, cached["qrels"], k)
                for metric, value in metrics.items():
                    totals[str(k)][metric] += value
                    row[f"{metric}_{k}"] = value
            per_query.append(row)
        count = max(sum(bool(row["evaluable"]) for row in query_cache.values()), 1)
        metrics = {
            str(k): {metric: round(value / count, 6) for metric, value in values.items()}
            for k, values in totals.items()
        }
        weights.append(
            {
                "ner_weight": ner_weight,
                "bm25_weight": bm25_weight,
                "metrics": metrics,
                "per_query": per_query,
            }
        )
        alpha += step

    def best(metric: str, k: int) -> dict[str, Any]:
        return max(weights, key=lambda row: row["metrics"][str(k)][metric])

    report = {
        "benchmark": metadata.get("dataset", source_dir.name),
        "queries": len(queries),
        "evaluation_queries_with_relevant_documents_in_pool": sum(
            bool(row["evaluable"]) for row in query_cache.values()
        ),
        "candidate_pool_size": len(candidate_ids),
        "top_k": top_k,
        "step": step,
        "common_pool_only": True,
        "ner_query_errors": ner_errors,
        "weights": weights,
        "best": {
            f"{metric}@{k}": {
                "ner_weight": best(metric, k)["ner_weight"],
                "bm25_weight": best(metric, k)["bm25_weight"],
                "value": best(metric, k)["metrics"][str(k)][metric],
            }
            for metric in ("precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k")
            for k in DEFAULT_KS
        },
    }
    (output_dir / "hybrid_weight_sweep.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "hybrid_weight_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ner_weight", "bm25_weight", "k", "precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k"])
        for row in weights:
            for k in DEFAULT_KS:
                values = row["metrics"][str(k)]
                writer.writerow([row["ner_weight"], row["bm25_weight"], k, values["precision_at_k"], values["recall_at_k"], values["f1_at_k"], values["ndcg_at_k"]])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--step", type=float, default=0.1)
    args = parser.parse_args()
    result = run_sweep(args.source_dir, args.output_dir, top_k=args.top_k, step=args.step)
    print(json.dumps(result["best"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

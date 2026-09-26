#!/usr/bin/env python3
"""Evaluate the mean P@1/P@3/P@5/P@10 protocol across the parameter grid.

The grouping threshold is an indexing parameter, therefore the NER index is
rebuilt once for each of its values.  The query NER output and BM25 results do
not change during the sweep and are cached, while the NER search threshold and
both Hybrid weights are crossed for every rebuilt index.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import Document, EntityMention
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service
from app.services.entity_index_score import entity_index_score
from app.services.evaluation_service import evaluate_ranking
from app.services.hybrid_service import hybrid_search_service
from app.services.ner_client import NERClient
from app.services.ner_index_service import rebuild_ner_index_for_corpus
from app.services.ner_query_service import extract_query_entities
from scripts.parameter_sweep import (
    EVALUATION_K,
    EVALUATION_KS,
    EVALUATION_NER_PROVIDER,
    INDEXING_GROUPING_THRESHOLDS,
    NER_WEIGHTS,
    SEARCH_THRESHOLDS,
    average_p_at_ks,
    parameter_grid,
)
from scripts.run_juristcu_benchmark import _load_benchmark, _result_ids


TOTAL_INDEX_RUNS = len(INDEXING_GROUPING_THRESHOLDS) + 1


def _empty_totals() -> dict[int, float]:
    return {k: 0.0 for k in EVALUATION_KS}


def _evaluate_p_at_ks(ids: list[str], qrels: dict[str, int]) -> dict[int, float]:
    relevant = [document_id for document_id, score in qrels.items() if score >= 1]
    return {
        k: float(evaluate_ranking(ids, relevant, k)["precision_at_k"])
        for k in EVALUATION_KS
    }


async def _extract_queries(
    queries: dict[str, str], provider: str,
) -> tuple[dict[str, list[dict[str, str | None]]], int]:
    """Extract each query once; thresholds only change entity matching."""

    client = NERClient(provider)
    result: dict[str, list[dict[str, str | None]]] = {}
    errors = 0
    for query_id, query in queries.items():
        entities, error = await extract_query_entities(query, client)
        result[query_id] = entities
        errors += int(error is not None)
    return result, errors


def _candidate_ids(db, corpus_id: str) -> set[str]:
    return set(
        str(value)
        for value in db.execute(
            select(Document.external_id)
            .join(EntityMention, EntityMention.document_id == Document.id)
            .where(Document.corpus_id == corpus_id)
            .distinct()
        ).scalars()
    )


def run_sweep(
    source_dir: Path,
    output_dir: Path,
    *,
    corpus_id: str | None = None,
    progress_callback: Callable[[int, int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run 150 settings and persist the winner by mean P@1/P@3/P@5/P@10."""

    queries, qrels = _load_benchmark(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = source_dir / "import_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    db = SessionLocal()
    try:
        selected_corpus_id = str(corpus_id or metadata.get("corpus_id") or corpus_service.active_id(db))
        # This protocol must use the same local BERTimbau LeNER-Br model for
        # document reindexing and query extraction, regardless of whichever
        # provider happened to be selected for the corpus beforehand.
        selected_provider = EVALUATION_NER_PROVIDER
    finally:
        db.close()

    query_entities, ner_query_errors = asyncio.run(_extract_queries(queries, selected_provider))
    configurations: list[dict[str, Any]] = []
    grouping_summaries: list[dict[str, Any]] = []

    for grouping_threshold in INDEXING_GROUPING_THRESHOLDS:
        db = SessionLocal()
        try:
            rebuild = asyncio.run(
                rebuild_ner_index_for_corpus(
                    db,
                    selected_corpus_id,
                    provider=selected_provider,
                    grouping_threshold=float(grouping_threshold),
                    concurrency=8,
                )
            )
            corpus_service.set_ner_provider(db, selected_corpus_id, selected_provider)
            corpus_service.set_ner_grouping_threshold(db, selected_corpus_id, grouping_threshold)
            db.commit()

            ner_candidate_ids = _candidate_ids(db, selected_corpus_id)
            corpus_size = int(
                db.scalar(
                    select(func.count()).select_from(Document).where(Document.corpus_id == selected_corpus_id)
                )
                or 0
            )
            pool_size = max(corpus_size, EVALUATION_K)
            bm25 = get_bm25_service(selected_corpus_id)
            query_cache: dict[str, dict[str, Any]] = {}
            for query_id, query in queries.items():
                query_cache[query_id] = {
                    # Use the whole corpus, exactly like /search/combined.
                    # Restricting BM25 to documents with NER mentions made the
                    # prior sweep evaluate a different ranking than the UI.
                    "qrels": qrels.get(query_id, {}),
                    "bm25": bm25.search_db(
                        db,
                        query,
                        top_k=pool_size,
                        min_score=0.0,
                        corpus_id=selected_corpus_id,
                    ),
                    "ner": {},
                }
                query_cache[query_id]["evaluable"] = any(
                    score >= 1 for score in query_cache[query_id]["qrels"].values()
                )

            for search_threshold in SEARCH_THRESHOLDS:
                for query_id, query in queries.items():
                    result = entity_index_score.search_db(
                        db,
                        query_entities[query_id],
                        query_text=query,
                        min_similarity=search_threshold / 100.0,
                        corpus_id=selected_corpus_id,
                    )
                    query_cache[query_id]["ner"][search_threshold] = result["documents"]

            evaluable_queries = sum(bool(cached["evaluable"]) for cached in query_cache.values())
            grouping_summaries.append(
                {
                    "grouping_threshold": grouping_threshold,
                    "corpus_documents": corpus_size,
                    "ner_documents_with_mentions": len(ner_candidate_ids),
                    "evaluable_queries": evaluable_queries,
                    "rebuild": rebuild,
                }
            )
            for parameters in parameter_grid():
                if parameters.grouping_threshold != grouping_threshold:
                    continue
                totals = _empty_totals()
                for cached in query_cache.values():
                    if not cached["evaluable"]:
                        continue
                    fused = hybrid_search_service.fuse(
                        cached["bm25"],
                        cached["ner"][parameters.search_threshold],
                        top_k=EVALUATION_K,
                        ner_weight=parameters.ner_weight / 100.0,
                        bm25_weight=parameters.bm25_weight / 100.0,
                    )
                    ids = _result_ids(fused, "hybrid")
                    for k, value in _evaluate_p_at_ks(ids, cached["qrels"]).items():
                        totals[k] += value
                p_at_k, mean_p_at_k = average_p_at_ks(totals, evaluable_queries)
                configurations.append(
                    {
                        "grouping_threshold": parameters.grouping_threshold,
                        "search_threshold": parameters.search_threshold,
                        "ner_weight": parameters.ner_weight,
                        "bm25_weight": parameters.bm25_weight,
                        "effective_ner_weight": round(parameters.ner_weight / 100.0, 6),
                        "effective_bm25_weight": round(parameters.bm25_weight / 100.0, 6),
                        "p_at_k": p_at_k,
                        "mean_p_at_k": mean_p_at_k,
                    }
                )
        finally:
            db.close()
        if progress_callback is not None:
            progress_callback(grouping_threshold, len(grouping_summaries), TOTAL_INDEX_RUNS, "Avaliação da indexação concluída")

    def best() -> dict[str, Any]:
        return max(configurations, key=lambda row: row["mean_p_at_k"])

    winning_configuration = best()
    # The five evaluated indexes are temporary states. Restore the winner so
    # an immediate normal search with the reported threshold and weights sees
    # exactly the same canonical-entity index as its evaluation measurement.
    if progress_callback is not None:
        progress_callback(
            winning_configuration["grouping_threshold"],
            len(INDEXING_GROUPING_THRESHOLDS),
            TOTAL_INDEX_RUNS,
            "Aplicando a configuração vencedora ao corpus",
        )
    db = SessionLocal()
    try:
        applied_index = asyncio.run(
            rebuild_ner_index_for_corpus(
                db,
                selected_corpus_id,
                provider=selected_provider,
                grouping_threshold=float(winning_configuration["grouping_threshold"]),
                concurrency=8,
            )
        )
        corpus_service.set_ner_provider(db, selected_corpus_id, selected_provider)
        corpus_service.set_ner_grouping_threshold(db, selected_corpus_id, winning_configuration["grouping_threshold"])
        db.commit()
    finally:
        db.close()
    if progress_callback is not None:
        progress_callback(
            winning_configuration["grouping_threshold"],
            TOTAL_INDEX_RUNS,
            TOTAL_INDEX_RUNS,
            "Configuração vencedora aplicada ao corpus",
        )

    report = {
        "report_version": 2,
        "benchmark": metadata.get("dataset", source_dir.name),
        "corpus_id": selected_corpus_id,
        "provider": selected_provider,
        "top_k": EVALUATION_K,
        "evaluation": {
            "metric": "mean_precision_at_k",
            "ks": list(EVALUATION_KS),
            "label": "Média de P@1, P@3, P@5 e P@10",
        },
        "search_thresholds": list(SEARCH_THRESHOLDS),
        "grouping_thresholds": list(INDEXING_GROUPING_THRESHOLDS),
        "ner_weights": list(NER_WEIGHTS),
        "configuration_count": len(configurations),
        "parameter_definition": {
            "grouping_threshold": "Similaridade mínima (%) para consolidar entidades na indexação NER.",
            "search_threshold": "Similaridade mínima (%) para correspondência de entidades na busca NER.",
            "weights": "Peso NER entre 10% e 50%; BM25 é sempre o complemento até 100%.",
        },
        "retrieval_scope": "Todo o corpus persistido; sem filtro de pool NER para BM25 ou qrels.",
        "ner_query_errors": ner_query_errors,
        "grouping_runs": grouping_summaries,
        "configurations": configurations,
        "best": {"mean_precision_at_k": winning_configuration},
        "applied_configuration": {
            **winning_configuration,
            "ner_provider": selected_provider,
            "top_k": EVALUATION_K,
            "bm25_min_score": 0.0,
            "index_rebuild": applied_index,
        },
    }
    (output_dir / "full_parameter_sweep.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "full_parameter_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "grouping_threshold", "search_threshold", "ner_weight", "bm25_weight",
            "effective_ner_weight", "effective_bm25_weight", "p_at_1", "p_at_3",
            "p_at_5", "p_at_10", "mean_p_at_k",
        ])
        for row in configurations:
            writer.writerow([
                row["grouping_threshold"], row["search_threshold"], row["ner_weight"],
                row["bm25_weight"], row["effective_ner_weight"], row["effective_bm25_weight"],
                row["p_at_k"]["1"], row["p_at_k"]["3"], row["p_at_k"]["5"],
                row["p_at_k"]["10"], row["mean_p_at_k"],
            ])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-id")
    args = parser.parse_args()
    report = run_sweep(
        args.source_dir,
        args.output_dir,
        corpus_id=args.corpus_id,
    )
    print(json.dumps(report["best"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

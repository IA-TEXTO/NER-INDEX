#!/usr/bin/env python3
"""Import a normalized retrieval benchmark and build all BertIndex indexes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sqlalchemy import delete, func, select

from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from app.services.embedding_service import embedding_service
from app.services.tfidf_service import tfidf_service
from scripts.import_juristcu import _extract_and_persist


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def import_benchmark(
    source_dir: Path,
    *,
    dataset_id: str,
    extract_ner: bool = True,
    ner_concurrency: int = 16,
    ner_retries: int = 1,
) -> dict:
    corpus_path = source_dir / "corpus.jsonl"
    queries_path = source_dir / "queries.csv"
    qrels_path = source_dir / "qrels.csv"
    if not all(path.exists() for path in (corpus_path, queries_path, qrels_path)):
        raise FileNotFoundError(
            "Benchmark normalizado incompleto: corpus.jsonl, queries.csv e qrels.csv são obrigatórios."
        )

    db = SessionLocal()
    imported = 0
    try:
        db.execute(delete(EntityMention))
        db.execute(delete(Document))
        db.execute(delete(Entity))
        db.commit()

        with corpus_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                external_id = str(item["_id"]).strip()
                content = str(item.get("text") or "").strip()
                if not external_id or not content:
                    continue
                db.add(
                    Document(
                        external_id=external_id,
                        title=str(item.get("title") or external_id),
                        content=content,
                        file_path=None,
                    )
                )
                imported += 1
                if imported % 500 == 0:
                    db.flush()
                    db.commit()
                    print(f"Imported documents: {imported}", flush=True)
        db.commit()

        ner_stats = {
            "ner_documents_processed": 0,
            "ner_documents_failed": 0,
            "ner_entities": 0,
            "ner_mentions": 0,
        }
        if extract_ner:
            documents = db.execute(select(Document).order_by(Document.id)).scalars().all()
            ner_stats = __import__("asyncio").run(
                _extract_and_persist(
                    db,
                    documents,
                    concurrency=ner_concurrency,
                    retries=ner_retries,
                )
            )

        candidate_ids = [
            str(value)
            for value in db.execute(
                select(Document.external_id)
                .join(EntityMention, EntityMention.document_id == Document.id)
                .distinct()
                .order_by(Document.external_id)
            ).scalars()
        ]
        with queries_path.open(encoding="utf-8-sig", newline="") as handle:
            query_count = sum(1 for _ in csv.DictReader(handle))
        with qrels_path.open(encoding="utf-8-sig", newline="") as handle:
            qrel_rows = list(csv.DictReader(handle))

        tfidf_stats = tfidf_service.rebuild(db)
        embedding_stats = embedding_service.rebuild(db)
        metadata = {
            "dataset": dataset_id,
            "documents": int(db.scalar(select(func.count()).select_from(Document)) or 0),
            "queries": query_count,
            "qrels": len(qrel_rows),
            "ner_comparable": bool(
                ner_stats["ner_documents_failed"] == 0 and candidate_ids
            ),
            "candidate_documents": len(candidate_ids),
            "ner_document_ids": candidate_ids,
            "tfidf": tfidf_stats,
            "embeddings": embedding_stats,
            **ner_stats,
        }
        (source_dir / "import_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metadata
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--ner-concurrency", type=int, default=16)
    parser.add_argument("--ner-retries", type=int, default=1)
    args = parser.parse_args()
    print(
        json.dumps(
            import_benchmark(
                args.source_dir,
                dataset_id=args.dataset_id,
                ner_concurrency=args.ner_concurrency,
                ner_retries=args.ner_retries,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()


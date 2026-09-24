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
from app.services.embedding_service import get_embedding_service
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service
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
    corpus_id: str | None = None,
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
        collection_id = corpus_service.normalize_id(corpus_id or dataset_id)
        corpus_service.get_or_create(
            db,
            collection_id,
            title=dataset_id,
            description="Corpus normalizado para experimento de recuperação.",
        )
        document_ids = select(Document.id).where(Document.corpus_id == collection_id)
        db.execute(delete(EntityMention).where(EntityMention.document_id.in_(document_ids)))
        db.execute(delete(Document).where(Document.corpus_id == collection_id))
        db.execute(delete(Entity).where(Entity.corpus_id == collection_id))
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
                        corpus_id=collection_id,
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
            documents = db.execute(
                select(Document).where(Document.corpus_id == collection_id).order_by(Document.id)
            ).scalars().all()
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
                .where(Document.corpus_id == collection_id)
                .distinct()
                .order_by(Document.external_id)
            ).scalars()
        ]
        with queries_path.open(encoding="utf-8-sig", newline="") as handle:
            query_count = sum(1 for _ in csv.DictReader(handle))
        with qrels_path.open(encoding="utf-8-sig", newline="") as handle:
            qrel_rows = list(csv.DictReader(handle))

        bm25_stats = get_bm25_service(collection_id).rebuild_for_corpus(db, collection_id)
        embedding_stats = get_embedding_service(collection_id).rebuild_for_corpus(db, collection_id)
        metadata = {
            "corpus_id": collection_id,
            "dataset": dataset_id,
            "documents": int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == collection_id)) or 0),
            "queries": query_count,
            "qrels": len(qrel_rows),
            "ner_comparable": bool(
                ner_stats["ner_documents_failed"] == 0 and candidate_ids
            ),
            "candidate_documents": len(candidate_ids),
            "ner_document_ids": candidate_ids,
            "bm25": bm25_stats,
            "embeddings": embedding_stats,
            **ner_stats,
        }
        (source_dir / "import_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        corpus_service.get_or_create(
            db,
            collection_id,
            title=dataset_id,
            description="Corpus normalizado para experimento de recuperação.",
            metadata=metadata,
        )
        db.commit()
        return metadata
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--corpus-id")
    parser.add_argument("--ner-concurrency", type=int, default=16)
    parser.add_argument("--ner-retries", type=int, default=1)
    args = parser.parse_args()
    print(
        json.dumps(
            import_benchmark(
                args.source_dir,
                dataset_id=args.dataset_id,
                corpus_id=args.corpus_id,
                ner_concurrency=args.ner_concurrency,
                ner_retries=args.ner_retries,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

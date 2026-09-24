#!/usr/bin/env python3
"""Measure PESSOA and LOCAL coverage in a normalized benchmark corpus."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, func, select

from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from scripts.import_juristcu import _extract_and_persist


def _read_corpus(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def run(source_dir: Path, output_dir: Path, *, concurrency: int, retries: int) -> dict:
    corpus_path = source_dir / "corpus.jsonl"
    manifest_path = source_dir / "selection_manifest.json"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus não encontrado: {corpus_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        db.execute(delete(EntityMention))
        db.execute(delete(Document))
        db.execute(delete(Entity))
        db.commit()

        imported = 0
        for item in _read_corpus(corpus_path):
            external_id = str(item.get("_id") or "").strip()
            content = str(item.get("text") or "").strip()
            if not external_id or not content:
                continue
            db.add(Document(external_id=external_id, title=str(item.get("title") or external_id), content=content))
            imported += 1
            if imported % 500 == 0:
                db.commit()
        db.commit()

        documents = db.execute(select(Document).order_by(Document.id)).scalars().all()
        ner_stats = asyncio.run(
            _extract_and_persist(db, documents, concurrency=concurrency, retries=retries)
        )

        per_type_rows = db.execute(
            select(
                Entity.type,
                func.count(func.distinct(Entity.id)).label("entities"),
                func.count(EntityMention.id).label("mentions"),
                func.count(func.distinct(EntityMention.document_id)).label("documents"),
            )
            .join(EntityMention, EntityMention.entity_id == Entity.id)
            .group_by(Entity.type)
            .order_by(Entity.type)
        ).all()
        per_type = {
            entity_type: {"entities": int(entities), "mentions": int(mentions), "documents": int(documents_count)}
            for entity_type, entities, mentions, documents_count in per_type_rows
        }
        person_docs = set(db.execute(
            select(EntityMention.document_id).join(Entity).where(Entity.type == "PESSOA").distinct()
        ).scalars())
        local_docs = set(db.execute(
            select(EntityMention.document_id).join(Entity).where(Entity.type == "LOCAL").distinct()
        ).scalars())
        any_entity_docs = int(
            db.scalar(select(func.count(func.distinct(EntityMention.document_id)))) or 0
        )
        report = {
            "dataset": "Ulysses-RFCorpus" if "ulysses" in source_dir.name.lower() else source_dir.name,
            "source_dir": str(source_dir),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "documents": imported,
            "ner": ner_stats,
            "coverage": {
                "documents_with_any_entity": any_entity_docs,
                "documents_with_any_entity_rate": round(any_entity_docs / imported, 6) if imported else 0.0,
                "documents_with_person": len(person_docs),
                "documents_with_person_rate": round(len(person_docs) / imported, 6) if imported else 0.0,
                "documents_with_local": len(local_docs),
                "documents_with_local_rate": round(len(local_docs) / imported, 6) if imported else 0.0,
                "documents_with_person_and_local": len(person_docs & local_docs),
                "documents_with_person_and_local_rate": round(len(person_docs & local_docs) / imported, 6) if imported else 0.0,
            },
            "per_entity_type": per_type,
            "selection_manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None,
            "methodology": {
                "text_source": "Corpus text field, without OCR transformation.",
                "index": "NER entities and mentions rebuilt in an isolated PostgreSQL database.",
                "labels_checked": ["PESSOA", "LOCAL"],
                "note": "Coverage measures NER mentions, not gold-standard entity-extraction precision.",
            },
        }
        (output_dir / "entity_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if args.concurrency < 1 or args.retries < 0:
        parser.error("--concurrency deve ser >= 1 e --retries deve ser >= 0")
    print(json.dumps(run(args.source_dir, args.output_dir, concurrency=args.concurrency, retries=args.retries), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

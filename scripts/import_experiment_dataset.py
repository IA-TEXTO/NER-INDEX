#!/usr/bin/env python3
"""Import a text benchmark into the local corpus for controlled experiments.

This command intentionally does not run OCR or the remote NER service. The
dataset contains deterministic entity annotations, so benchmark imports are
repeatable and do not depend on network availability.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sqlalchemy import delete, select

from app.db.database import SessionLocal
from app.db.models import Document, EntityMention
from app.services.embedding_service import get_embedding_service
from app.services.evaluation_service import load_evaluation_dataset
from app.services.index_service import IndexService
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service


def _entity_positions(text: str, value: str) -> list[tuple[int, int]]:
    return [
        (match.start(), match.end())
        for match in re.finditer(re.escape(value), text, flags=re.IGNORECASE)
    ]


def import_dataset(dataset_path: Path, rebuild_embeddings: bool = False, corpus_id: str = "legal-benchmark") -> dict[str, int]:
    dataset = load_evaluation_dataset(dataset_path)
    db = SessionLocal()
    collection_id = corpus_service.normalize_id(corpus_id)
    corpus_service.get_or_create(db, collection_id, title="Benchmark jurídico sintético", description="Corpus controlado de validação.")
    index_service = IndexService(db, collection_id)
    imported = 0
    mentions = 0

    try:
        for item in dataset["corpus"]:
            external_id = str(item["document_id"])
            text = str(item["text"])
            document = db.execute(
                select(Document).where(Document.corpus_id == collection_id, Document.external_id == external_id)
            ).scalar_one_or_none()

            if document is None:
                document = Document(
                    corpus_id=collection_id,
                    external_id=external_id,
                    title=item.get("title") or external_id,
                    content=text,
                    file_path=None,
                )
                db.add(document)
                db.flush()
            else:
                document.title = item.get("title") or external_id
                document.content = text
                db.execute(
                    delete(EntityMention).where(EntityMention.document_id == document.id)
                )
                db.flush()

            for entity_spec in item.get("entities", []):
                entity_type = str(entity_spec.get("type") or "ENTITY")
                value = str(entity_spec["value"])
                positions = _entity_positions(text, value)
                if not positions:
                    raise ValueError(
                        f"Entidade não encontrada no texto: {external_id}: {value}"
                    )

                entity, _ = index_service.get_or_create_entity(entity_type, value)
                for start, end in positions:
                    db.add(
                        EntityMention(
                            document_id=document.id,
                            entity_id=entity.id,
                            start_position=start,
                            end_position=end,
                            confidence=1.0,
                            context=index_service.context(text, start, end),
                        )
                    )
                    mentions += 1

            imported += 1

        db.commit()
        bm25_stats = get_bm25_service(collection_id).rebuild_for_corpus(db, collection_id)
        embedding_stats = None
        if rebuild_embeddings:
            embedding_stats = get_embedding_service(collection_id).rebuild_for_corpus(db, collection_id)

        return {
            "corpus_id": collection_id,
            "documents": imported,
            "mentions": mentions,
            "bm25_documents": int(bm25_stats["documents"]),
            "embedding_documents": int(embedding_stats["documents"])
            if embedding_stats
            else 0,
        }
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="experiments/datasets/legal_retrieval_benchmark.json",
        type=Path,
    )
    parser.add_argument(
        "--rebuild-embeddings",
        action="store_true",
        help="Reconstrói também o índice de embeddings; pode baixar/carregar o modelo.",
    )
    args = parser.parse_args()
    print(json.dumps(import_dataset(args.dataset, args.rebuild_embeddings), indent=2))


if __name__ == "__main__":
    main()

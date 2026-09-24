#!/usr/bin/env python3
"""Download, import and optionally NER-index the official JurisTCU IR benchmark.

JurisTCU supplies document-level relevance judgments, but no entity labels.
When --extract-ner is used, this command calls the NER service configured in
NER_API_URL and stores its real entities and mentions in the existing schema.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import html
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import delete, func, select

from app.core.config import settings
from app.db.database import SessionLocal
from app.db.models import Document, Entity, EntityMention
from app.services.embedding_service import get_embedding_service
from app.services.entity_normalizer import EntityNormalizer
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service

DATASET_ID = "LeandroRibeiro/JurisTCU"
DATASET_REVISION = "main"
BASE_URL = (
    "https://huggingface.co/datasets/LeandroRibeiro/JurisTCU/resolve/"
    f"{DATASET_REVISION}"
)
FILES = ("doc.csv", "query.csv", "qrel.csv")
NER_CHUNK_SIZE = 30000
TEXT_FIELDS = (
    "COLEGIADO", "AREA", "TEMA", "SUBTEMA", "ENUNCIADO", "EXCERTO",
    "AUTORTESE", "FUNCAOAUTORTESE", "TIPOPROCESSO", "TIPORECURSO",
    "INDEXACAO", "INDEXADORESCONSOLIDADOS", "PARAGRAFOLC",
    "REFERENCIALEGAL", "PUBLICACAOAPRESENTACAO", "PARADIGMATICO",
)


def _download(path: Path, force: bool = False) -> None:
    if path.exists() and path.stat().st_size > 0 and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{path.name}?download=true"
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "BertIndex/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response, path.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)


def ensure_files(source_dir: Path, force: bool = False) -> None:
    for filename in FILES:
        _download(source_dir / filename, force=force)


def _clean_html(value: str | None) -> str:
    value = html.unescape(value or "")
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _document_text(row: dict[str, str]) -> str:
    parts = []
    for field in TEXT_FIELDS:
        value = _clean_html(row.get(field))
        if value:
            parts.append(value)
    return "\n".join(parts)


def _read_queries_and_qrels(source_dir: Path) -> tuple[int, int, int, set[str]]:
    with (source_dir / "query.csv").open(encoding="utf-8-sig", newline="") as handle:
        queries = list(csv.DictReader(handle))
    with (source_dir / "qrel.csv").open(encoding="utf-8-sig", newline="") as handle:
        qrels = list(csv.DictReader(handle))
    qrel_document_ids = {str(row["DOC_ID"]).strip() for row in qrels}
    return len(queries), len(qrels), len(qrel_document_ids), qrel_document_ids


def _chunks(text: str, size: int = NER_CHUNK_SIZE) -> list[tuple[str, int]]:
    return [(text[start : start + size], start) for start in range(0, len(text), size)]


async def _extract_one(
    client: httpx.AsyncClient,
    document: Document,
    semaphore: asyncio.Semaphore,
    retries: int,
) -> tuple[int, dict[str, list[dict[str, Any]]] | None, str | None]:
    async with semaphore:
        try:
            entities: dict[str, list[dict[str, Any]]] = {}
            for chunk, offset in _chunks(document.content or ""):
                response_data = None
                for attempt in range(retries + 1):
                    try:
                        response = await client.post(
                            f"{settings.ner_api_url.rstrip('/')}/api/ner/extrair",
                            data={"texto": chunk, "formato": "json"},
                        )
                        response.raise_for_status()
                        response_data = response.json()
                        break
                    except Exception:
                        if attempt >= retries:
                            raise
                        await asyncio.sleep(1.5 * (attempt + 1))
                for entity_type, values in (response_data or {}).get("entidades", {}).items():
                    bucket = entities.setdefault(entity_type, [])
                    for raw in values or []:
                        item = dict(raw)
                        positions = []
                        for position in item.get("posicoes", []) or []:
                            start = position.get("inicio")
                            end = position.get("fim")
                            if start is None or end is None:
                                continue
                            positions.append(
                                {"inicio": int(start) + offset, "fim": int(end) + offset}
                            )
                        item["posicoes"] = positions
                        bucket.append(item)
            return document.id, entities, None
        except Exception as exc:
            return document.id, None, f"{type(exc).__name__}: {exc}"


def _persist_entities(
    db,
    documents: list[Document],
    extracted: list[tuple[int, dict[str, list[dict[str, Any]]] | None, str | None]],
) -> dict[str, int]:
    normalizer = EntityNormalizer()
    documents_by_id = {document.id: document for document in documents}
    entities_by_key: dict[tuple[str, str, str], Entity] = {}
    mentions = 0
    processed = 0
    failed = 0

    for document_id, entity_groups, error in extracted:
        document = documents_by_id[document_id]
        if error or entity_groups is None:
            failed += 1
            print(f"NER failed for {document.external_id}: {error}", flush=True)
            continue
        processed += 1
        for entity_type, values in entity_groups.items():
            for item in values:
                value = str(item.get("entidade") or "").strip()
                normalized = normalizer.normalize(value)
                if not normalized:
                    continue
                key = (document.corpus_id, str(entity_type), normalized)
                entity = entities_by_key.get(key)
                if entity is None:
                    entity = db.execute(
                        select(Entity).where(
                            Entity.corpus_id == key[0],
                            Entity.type == key[1],
                            Entity.normalized_value == key[2],
                        )
                    ).scalar_one_or_none()
                    if entity is None:
                        entity = Entity(
                            corpus_id=key[0],
                            type=key[1],
                            value=value,
                            normalized_value=normalized,
                        )
                        db.add(entity)
                        db.flush()
                    entities_by_key[key] = entity

                positions = item.get("posicoes") or []
                if not positions and value:
                    positions = [
                        {"inicio": match.start(), "fim": match.end()}
                        for match in re.finditer(
                            re.escape(value), document.content, re.IGNORECASE
                        )
                    ]
                for position in positions:
                    start = int(position["inicio"])
                    end = int(position["fim"])
                    if start < 0 or end <= start or end > len(document.content):
                        continue
                    db.add(
                        EntityMention(
                            document_id=document.id,
                            entity_id=entity.id,
                            start_position=start,
                            end_position=end,
                            confidence=item.get("confianca"),
                            context=document.content[
                                max(0, start - 80) : min(len(document.content), end + 80)
                            ].strip(),
                        )
                    )
                    mentions += 1

    db.commit()
    return {
        "ner_documents_processed": processed,
        "ner_documents_failed": failed,
        "ner_entities": len(entities_by_key),
        "ner_mentions": mentions,
    }


async def _extract_and_persist(
    db,
    documents: list[Document],
    *,
    concurrency: int,
    retries: int,
) -> dict[str, int]:
    limits = httpx.Limits(
        max_connections=max(concurrency, 1),
        max_keepalive_connections=max(concurrency, 1),
    )
    timeout = httpx.Timeout(180.0, connect=30.0)
    total = {
        "ner_documents_processed": 0,
        "ner_documents_failed": 0,
        "ner_entities": 0,
        "ner_mentions": 0,
    }
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        semaphore = asyncio.Semaphore(max(concurrency, 1))
        batch_size = max(concurrency * 4, 1)
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            extracted = await asyncio.gather(
                *(_extract_one(client, document, semaphore, retries) for document in batch)
            )
            stats = _persist_entities(db, batch, extracted)
            for key in total:
                total[key] += stats[key]
            print(
                f"NER indexed documents: {min(start + len(batch), len(documents))}/{len(documents)}",
                flush=True,
            )
    return total


def import_juristcu(
    source_dir: Path,
    *,
    rebuild_embeddings: bool = True,
    force_download: bool = False,
    extract_ner: bool = False,
    ner_qrel_only: bool = False,
    replace_corpus: bool = True,
    ner_concurrency: int = 16,
    ner_retries: int = 2,
    corpus_id: str = "juristcu",
) -> dict[str, Any]:
    ensure_files(source_dir, force=force_download)
    db = SessionLocal()
    imported = 0
    skipped = 0

    try:
        collection_id = corpus_service.normalize_id(corpus_id)
        corpus_service.get_or_create(db, collection_id, title=DATASET_ID, description="Corpus JurisTCU para experimentos.")
        query_count, qrel_count, qrel_document_count, qrel_document_ids = (
            _read_queries_and_qrels(source_dir)
        )

        if replace_corpus:
            document_ids = select(Document.id).where(Document.corpus_id == collection_id)
            db.execute(delete(EntityMention).where(EntityMention.document_id.in_(document_ids)))
            db.execute(delete(Document).where(Document.corpus_id == collection_id))
            db.execute(delete(Entity).where(Entity.corpus_id == collection_id))
            db.commit()

            with (source_dir / "doc.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    external_id = str(row.get("KEY") or "").strip()
                    content = _document_text(row)
                    if not external_id or not content:
                        skipped += 1
                        continue
                    number = _clean_html(row.get("NUMACORDAO"))
                    year = _clean_html(row.get("ANOACORDAO"))
                    title = f"Acórdão {number}" if number else f"JurisTCU {external_id}"
                    if year:
                        title += f" ({year})"
                    db.add(
                        Document(
                            corpus_id=collection_id,
                            external_id=external_id,
                            title=title,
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
        else:
            imported = int(
                db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == collection_id)) or 0
            )

        ner_stats = {
            "ner_documents_processed": 0,
            "ner_documents_failed": 0,
            "ner_entities": 0,
            "ner_mentions": 0,
        }
        ner_document_ids: list[str] = []
        if extract_ner:
            # Rebuilding the entity index from scratch makes reruns deterministic.
            document_ids = select(Document.id).where(Document.corpus_id == collection_id)
            db.execute(delete(EntityMention).where(EntityMention.document_id.in_(document_ids)))
            db.execute(delete(Entity).where(Entity.corpus_id == collection_id))
            db.commit()
            documents = db.execute(select(Document).where(Document.corpus_id == collection_id).order_by(Document.id)).scalars().all()
            if ner_qrel_only:
                documents = [
                    document
                    for document in documents
                    if document.external_id in qrel_document_ids
                ]
            ner_document_ids = [document.external_id for document in documents]
            ner_stats = asyncio.run(
                _extract_and_persist(
                    db,
                    documents,
                    concurrency=ner_concurrency,
                    retries=ner_retries,
                )
            )

        bm25_stats = get_bm25_service(collection_id).rebuild_for_corpus(db, collection_id)
        embedding_stats = get_embedding_service(collection_id).rebuild_for_corpus(db, collection_id) if rebuild_embeddings else None
        metadata = {
            "dataset": DATASET_ID,
            "revision": DATASET_REVISION,
            "source": BASE_URL,
            "corpus_id": collection_id,
            "documents": int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == collection_id)) or 0),
            "imported_documents": imported,
            "skipped_documents": skipped,
            "queries": query_count,
            "qrels": qrel_count,
            "qrel_documents": qrel_document_count,
            "document_text_fields": list(TEXT_FIELDS),
            "ner_annotations_imported": ner_stats["ner_mentions"],
            "ner_comparable": bool(extract_ner and not ner_stats["ner_documents_failed"]),
            "ner_api_url": settings.ner_api_url if extract_ner else None,
            "ner_qrel_only": ner_qrel_only,
            "ner_document_ids": ner_document_ids,
            **ner_stats,
            "bm25": bm25_stats,
            "embeddings": embedding_stats,
        }
        (source_dir / "import_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return metadata
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/benchmarks/juristcu"))
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--ner-only", action="store_true", help="Preserva os documentos e reconstrói apenas o índice NER.")
    parser.add_argument("--extract-ner", action="store_true")
    parser.add_argument("--ner-qrel-only", action="store_true", help="Extrai NER somente no pool de documentos julgados pelos qrels.")
    parser.add_argument("--ner-concurrency", type=int, default=16)
    parser.add_argument("--ner-retries", type=int, default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            import_juristcu(
                args.source_dir,
                rebuild_embeddings=not args.no_embeddings,
                force_download=args.force_download,
                extract_ner=args.extract_ner,
                ner_qrel_only=args.ner_qrel_only,
                replace_corpus=not args.ner_only,
                ner_concurrency=args.ner_concurrency,
                ner_retries=args.ner_retries,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

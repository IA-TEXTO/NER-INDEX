# betindex/app/api/routes/documents.py

import logging
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Document
from app.services.ocr_service import OCRService
from app.services.ner_client import NERClient
from app.services.index_service import IndexService
from app.services.bm25_service import get_bm25_service
from app.services.embedding_service import get_embedding_service
from app.services.corpus_service import corpus_service


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

ocr_service = OCRService()
ner_client = NERClient()
logger = logging.getLogger(__name__)


@router.get("")
def list_documents(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    corpus_id: str | None = Query(None),
    db: Session = Depends(get_db),
):
    """List the persisted corpus used by the NER and secondary indexes.

    BM25 and embeddings are corpus-level indexes, so their flags describe
    whether the persisted index currently exists. They are intentionally not
    stored as per-document columns in the NER schema.
    """

    selected_corpus_id = corpus_id or corpus_service.active_id(db)
    total = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == selected_corpus_id)) or 0)
    documents = db.execute(
        select(Document)
        .where(Document.corpus_id == selected_corpus_id)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .offset(offset)
        .limit(limit)
    ).scalars().all()

    bm25_service = get_bm25_service(selected_corpus_id)
    embedding_service = get_embedding_service(selected_corpus_id)
    bm25_files = (bm25_service.INDEX_FILENAME, bm25_service.METADATA_FILENAME)
    bm25_indexed = all(
        (bm25_service.index_dir / filename).exists()
        for filename in bm25_files
    )
    embedding_status = embedding_service.status()
    embeddings_indexed = bool(embedding_status["persisted"])

    return {
        "documents": [
            {
                "id": document.external_id,
                "title": document.title or document.external_id,
                "status": "indexed",
                "ner_indexed": True,
                "bm25_indexed": bm25_indexed,
                "embeddings_indexed": embeddings_indexed,
                "created_at": (
                    document.created_at.isoformat()
                    if document.created_at is not None
                    else None
                ),
            }
            for document in documents
        ],
        "total": total,
        "corpus_id": selected_corpus_id,
        "limit": limit,
        "offset": offset,
        "index_status": {
            "ner": True,
            "bm25": bm25_indexed,
            "embeddings": embeddings_indexed,
        },
    }


@router.post("/index")
async def index_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    document_id = str(uuid.uuid4())

    ext = Path(
        file.filename or ""
    ).suffix.lower()

    if ext not in {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tif",
        ".tiff",
    }:
        return {
            "status": "error",
            "message": f"Formato não suportado: {ext}",
        }

    d = Path("/app/data/documents")
    d.mkdir(
        parents=True,
        exist_ok=True,
    )

    fp = d / f"{document_id}{ext}"

    fp.write_bytes(
        await file.read()
    )

    text = ocr_service.extract_text(
        str(fp)
    )

    if not text:
        return {
            "status": "error",
            "message": "OCR não encontrou texto no documento.",
        }

    ner = await ner_client.extract_entities(
        text
    )

    selected_corpus_id = corpus_service.active_id(db)
    doc, total, response_entities = (
        IndexService(db, selected_corpus_id).index_document(
            document_id,
            text,
            ner.get("entidades", {}),
            file.filename,
            str(fp),
        )
    )

    # IDF depends on the complete corpus. Rebuild only after the NER
    # transaction has committed, and keep a successful NER upload successful
    # if a separate BM25 persistence issue occurs.
    try:
        bm25_status = {
            "status": "ok",
            "index": get_bm25_service(selected_corpus_id).rebuild_for_corpus(db, selected_corpus_id),
        }
    except Exception:
        logger.exception("Falha ao reconstruir o índice BM25 após upload")
        bm25_status = {
            "status": "error",
            "message": "O documento foi indexado no NER, mas o índice BM25 não foi reconstruído.",
        }

    try:
        embedding_enabled = os.getenv("EMBEDDING_AUTO_REBUILD", "true").lower() not in {
            "0",
            "false",
            "no",
        }
        embedding_status = {
            "status": "skipped",
            "message": "Rebuild automático de embeddings desativado.",
        }
        if embedding_enabled:
            embedding_status = {
                "status": "ok",
                "index": get_embedding_service(selected_corpus_id).rebuild_for_corpus(db, selected_corpus_id),
            }
    except Exception:
        logger.exception("Falha ao reconstruir o índice de embeddings após upload")
        embedding_status = {
            "status": "error",
            "message": "O documento foi indexado no NER/BM25, mas o índice de embeddings não foi reconstruído.",
        }

    return {
        "status": "ok",
        "document_id": doc.external_id,
        "corpus_id": selected_corpus_id,
        "filename": file.filename,
        "total_mentions": total,
        "entities": response_entities,
        "bm25": bm25_status,
        "embeddings": embedding_status,
    }

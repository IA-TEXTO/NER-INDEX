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
from app.services.tfidf_service import tfidf_service
from app.services.embedding_service import embedding_service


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
    db: Session = Depends(get_db),
):
    """List the persisted corpus used by the NER and secondary indexes.

    TF-IDF and embeddings are corpus-level indexes, so their flags describe
    whether the persisted index currently exists. They are intentionally not
    stored as per-document columns in the NER schema.
    """

    total = int(db.scalar(select(func.count()).select_from(Document)) or 0)
    documents = db.execute(
        select(Document)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .offset(offset)
        .limit(limit)
    ).scalars().all()

    tfidf_files = (
        tfidf_service.VECTOR_FILENAME,
        tfidf_service.MATRIX_FILENAME,
        tfidf_service.DOCUMENT_IDS_FILENAME,
        tfidf_service.METADATA_FILENAME,
    )
    tfidf_indexed = all(
        (tfidf_service.index_dir / filename).exists()
        for filename in tfidf_files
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
                "tfidf_indexed": tfidf_indexed,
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
        "limit": limit,
        "offset": offset,
        "index_status": {
            "ner": True,
            "tfidf": tfidf_indexed,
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

    doc, total, response_entities = (
        IndexService(db).index_document(
            document_id,
            text,
            ner.get("entidades", {}),
            file.filename,
            str(fp),
        )
    )

    # IDF depends on the complete corpus. Rebuild only after the NER
    # transaction has committed, and keep a successful NER upload successful
    # if a separate TF-IDF persistence issue occurs.
    try:
        tfidf_status = {
            "status": "ok",
            "index": tfidf_service.rebuild(db),
        }
    except Exception:
        logger.exception("Falha ao reconstruir o índice TF-IDF após upload")
        tfidf_status = {
            "status": "error",
            "message": "O documento foi indexado no NER, mas o índice TF-IDF não foi reconstruído.",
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
                "index": embedding_service.rebuild(db),
            }
    except Exception:
        logger.exception("Falha ao reconstruir o índice de embeddings após upload")
        embedding_status = {
            "status": "error",
            "message": "O documento foi indexado no NER/TF-IDF, mas o índice de embeddings não foi reconstruído.",
        }

    return {
        "status": "ok",
        "document_id": doc.external_id,
        "filename": file.filename,
        "total_mentions": total,
        "entities": response_entities,
        "tfidf": tfidf_status,
        "embeddings": embedding_status,
    }

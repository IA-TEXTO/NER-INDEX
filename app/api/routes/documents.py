# betindex/app/api/routes/documents.py

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.ocr_service import OCRService
from app.services.ner_client import NERClient
from app.services.index_service import IndexService
from app.services.tfidf_service import tfidf_service


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

ocr_service = OCRService()
ner_client = NERClient()
logger = logging.getLogger(__name__)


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

    return {
        "status": "ok",
        "document_id": doc.external_id,
        "filename": file.filename,
        "total_mentions": total,
        "entities": response_entities,
        "tfidf": tfidf_status,
    }

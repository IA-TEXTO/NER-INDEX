# betindex/app/api/routes/documents.py

import logging
import os
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Corpus, Document
from app.core.config import settings
from app.services.ocr_service import OCRService
from app.services.ner_client import MODELS, NERClient, available_models
from app.services.ner_index_service import rebuild_ner_index_for_corpus
from app.services.index_service import IndexService
from app.services.embedding_service import get_embedding_service
from app.services.corpus_service import corpus_service
from app.services.lexical_index_service import rebuild_lexical
from app.services.bm25_service import get_bm25_service
from app.services.tfidf_service import get_tfidf_service


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

ocr_service = OCRService()
logger = logging.getLogger(__name__)


class NERReindexRequest(BaseModel):
    provider: str = Field(..., description="Identificador do NER a aplicar")
    corpus_id: str | None = Field(None, description="Corpus persistido a reindexar; padrão: corpus ativo")
    all_corpora: bool = Field(False, description="Reprocessa todos os corpora persistidos")
    grouping_threshold: float = Field(85.0, ge=50.0, le=100.0, description="Similaridade mínima para agrupar entidades na indexação")
    lexical_method: Literal["bm25", "tfidf"] = Field("bm25", description="Índice lexical a reconstruir junto com o NER")


@router.get("/ner/models")
def ner_models(db: Session = Depends(get_db)):
    """List selectable extractors and the model pinned to the active corpus."""
    corpus_id = corpus_service.active_id(db)
    return {
        "corpus_id": corpus_id,
        "selected_provider": corpus_service.ner_provider(db, corpus_id),
        "grouping_threshold": corpus_service.ner_grouping_threshold(db, corpus_id),
        "device": settings.ner_device,
        "models": available_models(),
    }


@router.get("/ner/corpora")
def ner_corpora(db: Session = Depends(get_db)):
    """List persisted corpora available for an explicit NER rebuild."""
    corpora = corpus_service.list(db)
    for corpus in corpora:
        corpus["grouping_threshold"] = corpus_service.ner_grouping_threshold(db, corpus["id"])
        corpus["lexical_method"] = corpus_service.lexical_method(db, corpus["id"])
    return {"active_corpus_id": corpus_service.active_id(db), "corpora": corpora}


@router.post("/ner/reindex")
async def reindex_ner(request: NERReindexRequest, db: Session = Depends(get_db)):
    """Apply the selected NER to a chosen corpus or every persisted corpus."""
    if request.provider not in MODELS:
        raise HTTPException(status_code=422, detail="NER selecionado não existe.")
    selected = corpus_service.normalize_id(request.corpus_id) if request.corpus_id else corpus_service.active_id(db)
    if not request.all_corpora and db.get(Corpus, selected) is None:
        raise HTTPException(status_code=404, detail="Corpus selecionado não existe.")
    corpus_ids = (
        [corpus.id for corpus in db.execute(select(Corpus).order_by(Corpus.created_at)).scalars().all()]
        if request.all_corpora else [selected]
    )
    results = []
    try:
        for corpus_id in corpus_ids:
            result = await rebuild_ner_index_for_corpus(
                db, corpus_id, provider=request.provider, concurrency=8,
                grouping_threshold=request.grouping_threshold,
            )
            corpus_service.set_ner_provider(
                db, corpus_id, request.provider, MODELS[request.provider].model_name
            )
            corpus_service.set_ner_grouping_threshold(db, corpus_id, request.grouping_threshold)
            lexical_method, lexical_index = rebuild_lexical(db, corpus_id, request.lexical_method)
            result["lexical_method"] = lexical_method
            result["lexical_index"] = lexical_index
            db.commit()
            results.append({"corpus_id": corpus_id, **result})
    except Exception as exc:
        db.rollback()
        logger.exception("Falha ao reindexar NER")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "provider": request.provider, "grouping_threshold": request.grouping_threshold, "lexical_method": request.lexical_method, "reindexed": results}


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

    lexical_method = corpus_service.lexical_method(db, selected_corpus_id)
    lexical_service = get_tfidf_service(selected_corpus_id) if lexical_method == "tfidf" else get_bm25_service(selected_corpus_id)
    embedding_service = get_embedding_service(selected_corpus_id)
    if lexical_method == "tfidf":
        lexical_files = (lexical_service.VECTOR_FILENAME, lexical_service.MATRIX_FILENAME, lexical_service.METADATA_FILENAME)
    else:
        lexical_files = (lexical_service.INDEX_FILENAME, lexical_service.METADATA_FILENAME)
    bm25_indexed = all((lexical_service.index_dir / filename).exists() for filename in lexical_files)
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

    selected_corpus_id = corpus_service.active_id(db)
    ner = await NERClient(corpus_service.ner_provider(db, selected_corpus_id)).extract_entities(
        text
    )

    doc, total, response_entities = (
        IndexService(
            db,
            selected_corpus_id,
            grouping_threshold=corpus_service.ner_grouping_threshold(db, selected_corpus_id),
        ).index_document(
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
            "method": corpus_service.lexical_method(db, selected_corpus_id),
            "index": rebuild_lexical(db, selected_corpus_id)[1],
        }
    except Exception:
        logger.exception("Falha ao reconstruir o índice lexical após upload")
        bm25_status = {
            "status": "error",
            "message": "O documento foi indexado no NER, mas o índice lexical não foi reconstruído.",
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

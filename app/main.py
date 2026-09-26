import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.database import Base, engine
from app.db.migrations import migrate_legacy_index_files, upgrade_schema
from app.api.routes.documents import router as documents_router
from app.api.routes.search import router as search_router
from app.api.routes.bm25 import router as bm25_router
from app.api.routes.hybrid import router as hybrid_router
from app.api.routes.embeddings import router as embeddings_router
from app.api.routes.experiments import router as experiments_router

Base.metadata.create_all(bind=engine)
upgrade_schema(engine)
migrate_legacy_index_files()
app = FastAPI(title="BertIndex", version="1.0.0")

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:4173,http://127.0.0.1:5173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router, prefix="/api")
app.include_router(search_router, prefix="/api")
app.include_router(bm25_router, prefix="/api")
app.include_router(hybrid_router, prefix="/api")
app.include_router(embeddings_router, prefix="/api")
app.include_router(experiments_router, prefix="/api")


@app.get("/")
def health():
    return {"status": "ok", "service": "BertIndex", "ocr_provider": os.getenv("OCR_PROVIDER", "remote-api")}

"""Independent semantic embedding index for the OCR document corpus.

This service is deliberately separate from NER, BM25 and Hybrid Search. It
encodes the complete ``documents.content`` text with a SentenceTransformer,
persists normalized document vectors and ranks queries by cosine similarity.
The Hybrid endpoint never consumes this index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np


logger = logging.getLogger(__name__)
_shared_model: Any | None = None
_shared_model_lock = threading.RLock()


class EmbeddingService:
    """Build, persist and query a corpus-level semantic vector index."""

    INDEX_FORMAT_VERSION = 1
    DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    MATRIX_FILENAME = "embedding_matrix.npy"
    DOCUMENT_IDS_FILENAME = "embedding_document_ids.json"
    METADATA_FILENAME = "embedding_metadata.json"

    def __init__(
        self,
        index_dir: str | Path | None = None,
        model_name: str | None = None,
        model: Any | None = None,
    ):
        configured_dir = index_dir or os.getenv("EMBEDDING_INDEX_DIR", "data/embeddings")
        self.index_dir = Path(configured_dir)
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL_NAME",
            self.DEFAULT_MODEL_NAME,
        )
        self.device = os.getenv("EMBEDDING_DEVICE", "cpu")
        self._model = model
        self._lock = threading.RLock()
        # SentenceTransformer is lazily loaded by search requests. The
        # Experiments page can issue several embedding searches concurrently;
        # without a dedicated lock, two constructors can race while the
        # Transformers model is still on the meta device.
        self._model_lock = threading.RLock()
        self._matrix: np.ndarray | None = None
        self._document_ids: list[int] = []
        self._corpus_signature: str | None = None
        self._loaded = False

    @staticmethod
    def _document_id(document: Any) -> int:
        return int(document.id)

    @classmethod
    def _signature(cls, documents: Iterable[Any]) -> str:
        digest = hashlib.sha256()
        for document in sorted(documents, key=cls._document_id):
            digest.update(str(cls._document_id(document)).encode("utf-8"))
            digest.update(b"\0")
            digest.update((document.content or "").encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def build_snippet(content: str | None, query: str, window: int = 180) -> str | None:
        if not content:
            return None
        import re

        terms = [term for term in query.split() if len(term) > 2]
        match = None
        for term in terms:
            match = re.search(re.escape(term), content, flags=re.IGNORECASE)
            if match:
                break
        if match is None:
            return content[: window * 2].strip()
        start = max(0, match.start() - window)
        end = min(len(content), match.end() + window)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(content) else ""
        return prefix + content[start:end].strip() + suffix

    def _get_model(self):
        global _shared_model
        with self._model_lock:
            if self._model is None:
                with _shared_model_lock:
                    if _shared_model is None:
                        try:
                            from sentence_transformers import SentenceTransformer
                        except ImportError as exc:
                            raise RuntimeError(
                                "sentence-transformers não está instalado no backend."
                            ) from exc
                        logger.info("Loading embedding model: %s", self.model_name)
                        _shared_model = SentenceTransformer(self.model_name, device=self.device)
                        logger.info("Embedding model loaded: %s", self.model_name)
                    self._model = _shared_model
            return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # Encoding is also serialized. Apart from initialization, some
        # Transformers modules mutate internal buffers during inference and
        # are not safe to enter concurrently from multiple API requests.
        with self._model_lock:
            vectors = self._get_model().encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    def rebuild_from_documents(
        self,
        documents: Iterable[Any],
        *,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Encode the complete corpus from objects exposing id and content."""

        ordered_documents = sorted(documents, key=self._document_id)
        document_ids = [self._document_id(document) for document in ordered_documents]
        texts = [document.content or "" for document in ordered_documents]
        matrix = self._encode(texts)
        signature = self._signature(ordered_documents)

        with self._lock:
            self._matrix = matrix
            self._document_ids = document_ids
            self._corpus_signature = signature
            self._loaded = True
            if persist:
                self._persist_locked()
            stats = self._stats_locked()

        logger.info(
            "Embedding index rebuilt: documents=%s dimension=%s model=%s",
            stats["documents"],
            stats["dimension"],
            self.model_name,
        )
        return stats

    def rebuild(self, db) -> dict[str, Any]:
        """Rebuild the persisted index from the SQL documents table."""

        from sqlalchemy import select

        from app.db.models import Document

        documents = db.execute(select(Document).order_by(Document.id)).scalars().all()
        return self.rebuild_from_documents(documents)

    def rebuild_for_corpus(self, db, corpus_id: str | None = None) -> dict[str, Any]:
        from sqlalchemy import select
        from app.db.models import Document

        statement = select(Document)
        if corpus_id is not None:
            statement = statement.where(Document.corpus_id == corpus_id)
        documents = db.execute(statement.order_by(Document.id)).scalars().all()
        return self.rebuild_from_documents(documents)

    def search_db(
        self,
        db,
        query: str,
        *,
        top_k: int = 10,
        min_score: float = 0.25,
        corpus_id: str | None = None,
        candidate_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Ensure the index represents the corpus and return ranked hits."""

        from sqlalchemy import select

        from app.db.models import Document

        statement = select(Document)
        if corpus_id is not None:
            statement = statement.where(Document.corpus_id == corpus_id)
        documents = db.execute(statement.order_by(Document.id)).scalars().all()
        current_signature = self._signature(documents)

        with self._lock:
            if not self._loaded:
                try:
                    self._load_locked()
                except FileNotFoundError:
                    pass
            loaded_signature = self._corpus_signature if self._loaded else None

        if loaded_signature != current_signature:
            self.rebuild_from_documents(documents)

        documents_by_id = {self._document_id(document): document for document in documents}
        results = self.search(query, top_k=len(documents), min_score=min_score)
        filtered_results = []
        for result in results:
            document = documents_by_id.get(result["document_id_internal"])
            if document is None or (candidate_document_ids is not None and document.external_id not in candidate_document_ids):
                continue
            result["document_id"] = document.external_id
            result["title"] = document.title
            result["snippet"] = self.build_snippet(document.content, query)
            del result["document_id_internal"]
            result["rank"] = len(filtered_results) + 1
            filtered_results.append(result)
            if len(filtered_results) >= top_k:
                break

        logger.info(
            'Embedding query="%s" candidates=%s results=%s top_score=%s',
            query,
            len(documents),
            len(filtered_results),
            filtered_results[0]["score"] if filtered_results else 0.0,
        )
        return filtered_results

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        min_score: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Rank indexed documents by cosine similarity to the query vector."""

        if top_k <= 0 or not query.strip():
            return []

        with self._lock:
            if not self._loaded:
                self._load_locked()
            matrix = self._matrix
            document_ids = list(self._document_ids)

        if matrix is None or not document_ids or matrix.size == 0:
            return []

        query_vector = self._encode([query])[0]
        scores = matrix @ query_vector
        ranked_indexes = np.argsort(-scores, kind="stable")
        results = []
        for index in ranked_indexes:
            score = float(scores[int(index)])
            if score < min_score:
                break
            results.append(
                {
                    "document_id_internal": document_ids[int(index)],
                    "score": round(score, 4),
                    "rank": len(results) + 1,
                }
            )
            if len(results) >= top_k:
                break
        return results

    def load(self) -> dict[str, Any]:
        with self._lock:
            self._load_locked()
            return self._stats_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._stats_locked(),
                "model_name": self.model_name,
                "loaded": self._loaded,
                "persisted": all(
                    (self.index_dir / filename).exists()
                    for filename in (
                        self.MATRIX_FILENAME,
                        self.DOCUMENT_IDS_FILENAME,
                        self.METADATA_FILENAME,
                    )
                ),
            }

    def _load_locked(self) -> None:
        if self._loaded:
            return

        matrix_path = self.index_dir / self.MATRIX_FILENAME
        ids_path = self.index_dir / self.DOCUMENT_IDS_FILENAME
        metadata_path = self.index_dir / self.METADATA_FILENAME
        if not all(path.exists() for path in (matrix_path, ids_path, metadata_path)):
            raise FileNotFoundError(
                "Índice de embeddings não encontrado; execute uma reconstrução."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("index_format_version") != self.INDEX_FORMAT_VERSION
            or metadata.get("model_name") != self.model_name
        ):
            raise FileNotFoundError(
                "Índice de embeddings incompatível com a configuração atual; reconstrução necessária."
            )
        self._matrix = np.load(matrix_path)
        self._document_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        self._corpus_signature = metadata["corpus_signature"]
        self._loaded = True

    def _persist_locked(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_numpy(self._matrix, self.index_dir / self.MATRIX_FILENAME)
        self._atomic_json(self._document_ids, self.index_dir / self.DOCUMENT_IDS_FILENAME)
        self._atomic_json(
            {
                "index_format_version": self.INDEX_FORMAT_VERSION,
                "model_name": self.model_name,
                "corpus_signature": self._corpus_signature,
                "documents": len(self._document_ids),
                "dimension": int(self._matrix.shape[1]) if self._matrix is not None and self._matrix.ndim == 2 else 0,
            },
            self.index_dir / self.METADATA_FILENAME,
        )

    @staticmethod
    def _atomic_numpy(value: np.ndarray | None, destination: Path) -> None:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix="." + destination.name + ".",
            suffix=".npy",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.save(temporary_path, value if value is not None else np.empty((0, 0), dtype=np.float32))
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _atomic_json(value: Any, destination: Path) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix="." + destination.name + ".",
            delete=False,
        ) as temporary:
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _stats_locked(self) -> dict[str, Any]:
        matrix_shape = list(self._matrix.shape) if self._matrix is not None else [0, 0]
        return {
            "documents": len(self._document_ids),
            "dimension": matrix_shape[1] if len(matrix_shape) == 2 else 0,
            "matrix_shape": matrix_shape,
            "index_dir": str(self.index_dir),
        }


embedding_service = EmbeddingService()
_corpus_services: dict[str, EmbeddingService] = {}
_corpus_services_lock = threading.RLock()


def get_embedding_service(corpus_id: str) -> EmbeddingService:
    """Return the persisted semantic index dedicated to one corpus."""

    import re

    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(corpus_id)).strip("-") or "default"
    with _corpus_services_lock:
        service = _corpus_services.get(safe_id)
        if service is None:
            root = Path(os.getenv("EMBEDDING_INDEX_DIR", "data/embeddings"))
            service = EmbeddingService(index_dir=root / safe_id)
            _corpus_services[safe_id] = service
        return service

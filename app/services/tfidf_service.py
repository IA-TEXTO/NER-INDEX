"""Independent TF-IDF index for the document corpus.

The NER index and its entity normalisation rules are intentionally not used
here. This service works only with the OCR text stored in documents.content
and keeps its own persisted representation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)


# A small, explicit list keeps the experiment reproducible and avoids pulling
# a corpus or a heavyweight NLP package into the application.
PORTUGUESE_STOPWORDS = frozenset(
    {
        "a", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles",
        "aquilo", "as", "ate", "com", "como", "da", "das", "de",
        "dela", "delas", "dele", "deles", "depois", "do", "dos", "e",
        "ela", "elas", "ele", "eles", "em", "entre", "era", "eram",
        "essa", "essas", "esse", "esses", "esta", "estao", "estas",
        "este", "estes", "eu", "foi", "foram", "ha", "isso", "isto",
        "ja", "la", "lhe", "lhes", "mais", "mas", "me", "mesmo",
        "meu", "meus", "minha", "minhas", "na", "nas", "nem", "no",
        "nos", "nossa", "nossas", "nosso", "nossos", "num", "numa", "o",
        "os", "ou", "para", "pela", "pelas", "pelo", "pelos", "por",
        "qual", "quando", "que", "quem", "se", "sem", "ser", "seu",
        "seus", "sua", "suas", "sao", "tambem", "te", "tem", "tendo",
        "ter", "todos", "toda", "todas", "todo", "tu", "um", "uma",
        "umas", "uns", "vai", "voce", "voces",
    }
)


class TfidfService:
    """Build, persist and query a corpus-level TF-IDF representation.

    A complete rebuild is deliberate: IDF depends on the complete corpus, so
    adding one document invalidates the previous fitted vectorizer and matrix.
    """

    INDEX_FORMAT_VERSION = 2
    NGRAM_RANGE = (1, 2)
    VECTOR_FILENAME = "tfidf_vectorizer.joblib"
    MATRIX_FILENAME = "tfidf_matrix.joblib"
    DOCUMENT_IDS_FILENAME = "document_ids.json"
    METADATA_FILENAME = "tfidf_metadata.json"

    def __init__(self, index_dir: str | Path | None = None):
        configured_dir = index_dir or os.getenv("TFIDF_INDEX_DIR", "data/tfidf")
        self.index_dir = Path(configured_dir)
        self._lock = threading.RLock()
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: sparse.csr_matrix | None = None
        self._document_ids: list[int] = []
        self._corpus_signature: str | None = None
        self._loaded = False

    @staticmethod
    def preprocess_text(text: str | None) -> str:
        """Return the deterministic lexical representation used by index/query."""

        normalized = unicodedata.normalize("NFKD", text or "")
        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )
        normalized = normalized.replace("\u00ad", "").lower()
        normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
        tokens = [
            token
            for token in normalized.split()
            if token not in PORTUGUESE_STOPWORDS
        ]
        return " ".join(tokens)

    @staticmethod
    def build_snippet(content: str | None, query: str, window: int = 180) -> str | None:
        if not content:
            return None
        terms = [term for term in re.split(r"\s+", query or "") if len(term) > 2]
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

    def rebuild_from_documents(
        self,
        documents: Iterable[Any],
        *,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Fit the complete index from objects exposing id and content."""

        ordered_documents = sorted(documents, key=self._document_id)
        document_ids = [self._document_id(document) for document in ordered_documents]
        texts = [self.preprocess_text(document.content) for document in ordered_documents]

        with self._lock:
            vectorizer = TfidfVectorizer(
                lowercase=False,
                preprocessor=None,
                tokenizer=str.split,
                token_pattern=None,
                norm="l2",
                ngram_range=self.NGRAM_RANGE,
                dtype=np.float32,
            )

            if texts and any(texts):
                matrix = vectorizer.fit_transform(texts).tocsr()
            else:
                # sklearn cannot fit an empty vocabulary. Keep a valid empty
                # sparse matrix so an all-empty corpus is still representable.
                matrix = sparse.csr_matrix(
                    (len(texts), 0),
                    dtype=np.float32,
                )

            signature = self._signature(ordered_documents)
            self._vectorizer = vectorizer
            self._matrix = matrix
            self._document_ids = document_ids
            self._corpus_signature = signature
            self._loaded = True

            if persist:
                self._persist_locked()

            stats = self._stats_locked()

        logger.info(
            "TF-IDF index rebuilt: documents=%s vocabulary=%s matrix_shape=%s",
            stats["documents"],
            stats["vocabulary"],
            stats["matrix_shape"],
        )
        return stats

    def rebuild(self, db, corpus_id: str | None = None) -> dict[str, Any]:
        """Rebuild the persisted index from the SQL documents table."""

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
        min_score: float = 0.05,
        corpus_id: str | None = None,
        candidate_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Ensure the index represents the current corpus and return ranked hits."""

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
        if candidate_document_ids is not None:
            results = [r for r in results if (documents_by_id.get(r["document_id_internal"]) and documents_by_id[r["document_id_internal"]].external_id in candidate_document_ids)]
        results = results[:top_k]
        for result in results:
            document = documents_by_id.get(result["document_id_internal"])
            if document is None:
                continue
            result["document_id"] = document.external_id
            result["title"] = document.title
            result["snippet"] = self.build_snippet(document.content, query)
            del result["document_id_internal"]

        logger.info(
            'TF-IDF query="%s" candidates=%s results=%s top_score=%s',
            query,
            len(documents),
            len(results),
            results[0]["score"] if results else 0.0,
        )
        return results

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Rank indexed documents by cosine similarity to query."""

        if top_k <= 0:
            return []

        with self._lock:
            if not self._loaded:
                self._load_locked()

            if (
                self._vectorizer is None
                or self._matrix is None
                or not self._document_ids
                or not getattr(self._vectorizer, "vocabulary_", {})
            ):
                return []

            processed_query = self.preprocess_text(query)
            if not processed_query:
                return []

            query_vector = self._vectorizer.transform([processed_query])
            scores = cosine_similarity(query_vector, self._matrix).ravel()
            ranked_indexes = np.argsort(-scores, kind="stable")

            results = []
            for index in ranked_indexes:
                score = float(scores[index])
                if score < min_score:
                    break
                results.append(
                    {
                        "document_id_internal": self._document_ids[int(index)],
                        "score": round(score, 4),
                        "rank": len(results) + 1,
                    }
                )
                if len(results) >= top_k:
                    break

            return results

    def load(self) -> dict[str, Any]:
        """Load the persisted index, mainly useful for diagnostics."""

        with self._lock:
            self._load_locked()
            return self._stats_locked()

    def _load_locked(self) -> None:
        if self._loaded:
            return

        paths = [
            self.index_dir / self.VECTOR_FILENAME,
            self.index_dir / self.MATRIX_FILENAME,
            self.index_dir / self.DOCUMENT_IDS_FILENAME,
            self.index_dir / self.METADATA_FILENAME,
        ]
        if not all(path.exists() for path in paths):
            raise FileNotFoundError(
                "Índice TF-IDF persistido não encontrado; execute uma reconstrução."
            )

        self._vectorizer = joblib.load(paths[0])
        self._matrix = joblib.load(paths[1])
        self._document_ids = json.loads(paths[2].read_text(encoding="utf-8"))
        metadata = json.loads(paths[3].read_text(encoding="utf-8"))
        if (
            metadata.get("index_format_version") != self.INDEX_FORMAT_VERSION
            or tuple(metadata.get("ngram_range", [])) != self.NGRAM_RANGE
        ):
            raise FileNotFoundError(
                "Índice TF-IDF incompatível com a configuração atual; reconstrução necessária."
            )
        self._corpus_signature = metadata["corpus_signature"]
        self._loaded = True

    def _persist_locked(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_joblib(self._vectorizer, self.index_dir / self.VECTOR_FILENAME)
        self._atomic_joblib(self._matrix, self.index_dir / self.MATRIX_FILENAME)
        self._atomic_json(self._document_ids, self.index_dir / self.DOCUMENT_IDS_FILENAME)
        self._atomic_json(
            {
                "index_format_version": self.INDEX_FORMAT_VERSION,
                "ngram_range": list(self.NGRAM_RANGE),
                "corpus_signature": self._corpus_signature,
                "documents": len(self._document_ids),
                "vocabulary": self._vocabulary_size(),
            },
            self.index_dir / self.METADATA_FILENAME,
        )

    @staticmethod
    def _atomic_joblib(value: Any, destination: Path) -> None:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix="." + destination.name + ".",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            joblib.dump(value, temporary_path)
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
        vocabulary = self._vocabulary_size()
        matrix_shape = list(self._matrix.shape) if self._matrix is not None else [0, 0]
        return {
            "documents": len(self._document_ids),
            "vocabulary": vocabulary,
            "matrix_shape": matrix_shape,
            "index_dir": str(self.index_dir),
        }

    def status(self) -> dict[str, Any]:
        """Return the same persistence diagnostics exposed by BM25."""

        with self._lock:
            persisted = all(
                (self.index_dir / filename).exists()
                for filename in (
                    self.VECTOR_FILENAME,
                    self.MATRIX_FILENAME,
                    self.DOCUMENT_IDS_FILENAME,
                    self.METADATA_FILENAME,
                )
            )
            stats = self._stats_locked()
            if not self._loaded and persisted:
                try:
                    metadata = json.loads(
                        (self.index_dir / self.METADATA_FILENAME).read_text(encoding="utf-8")
                    )
                    stats["documents"] = int(metadata.get("documents", 0))
                    stats["vocabulary"] = int(metadata.get("vocabulary", 0))
                except (OSError, TypeError, ValueError):
                    persisted = False
            return {**stats, "loaded": self._loaded, "persisted": persisted}

    def _vocabulary_size(self) -> int:
        if self._vectorizer is None:
            return 0
        return len(getattr(self._vectorizer, "vocabulary_", {}))


tfidf_service = TfidfService()
_corpus_services: dict[str, TfidfService] = {}
_corpus_services_lock = threading.RLock()


def get_tfidf_service(corpus_id: str) -> TfidfService:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(corpus_id)).strip("-") or "default"
    with _corpus_services_lock:
        service = _corpus_services.get(safe_id)
        if service is None:
            root = Path(os.getenv("TFIDF_INDEX_DIR", "data/tfidf"))
            service = TfidfService(index_dir=root / safe_id)
            _corpus_services[safe_id] = service
        return service

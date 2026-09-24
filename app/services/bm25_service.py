"""Persistent BM25 Okapi index built from complete document text.

Text is Unicode-normalized, lowercased, stripped of punctuation and Portuguese
stopwords, then represented by unigrams and adjacent bigrams. BM25 uses k1=1.5
and b=0.75. Query scores are normalized by the maximum score for that query
for transparent fusion with the NER score; the raw Okapi score is returned too.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

PORTUGUESE_STOPWORDS = frozenset({
    "a", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles", "aquilo",
    "as", "ate", "com", "como", "da", "das", "de", "dela", "delas", "dele",
    "deles", "depois", "do", "dos", "e", "ela", "elas", "ele", "eles", "em",
    "entre", "era", "eram", "essa", "essas", "esse", "esses", "esta", "estao",
    "estas", "este", "estes", "eu", "foi", "foram", "ha", "isso", "isto", "ja",
    "la", "lhe", "lhes", "mais", "mas", "me", "mesmo", "meu", "meus", "minha",
    "minhas", "na", "nas", "nem", "no", "nos", "nossa", "nossas", "nosso",
    "nossos", "num", "numa", "o", "os", "ou", "para", "pela", "pelas", "pelo",
    "pelos", "por", "qual", "quando", "que", "quem", "se", "sem", "ser", "seu",
    "seus", "sua", "suas", "sao", "tambem", "te", "tem", "tendo", "ter", "todos",
    "toda", "todas", "todo", "tu", "um", "uma", "umas", "uns", "vai", "voce",
    "voces",
})


class BM25Service:
    K1 = 1.5
    B = 0.75
    INDEX_FILENAME = "bm25_index.json"
    METADATA_FILENAME = "bm25_metadata.json"

    def __init__(self, index_dir: str | Path | None = None):
        self.index_dir = Path(index_dir or os.getenv("BM25_INDEX_DIR", "data/bm25"))
        self._lock = threading.RLock()
        self._document_ids: list[int] = []
        self._tokens: list[list[str]] = []
        self._frequencies: list[Counter[str]] = []
        self._document_frequencies: Counter[str] = Counter()
        self._average_length = 0.0
        self._signature: str | None = None
        self._loaded = False

    @staticmethod
    def preprocess_text(text: str | None) -> list[str]:
        normalized = unicodedata.normalize("NFKD", text or "")
        normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        normalized = normalized.replace("\u00ad", "").lower()
        normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
        words = [word for word in normalized.split() if word not in PORTUGUESE_STOPWORDS]
        bigrams = [f"{left}__{right}" for left, right in zip(words, words[1:])]
        return words + bigrams

    @staticmethod
    def build_snippet(content: str | None, query: str, window: int = 180) -> str | None:
        if not content:
            return None
        terms = [term for term in re.split(r"\s+", query or "") if len(term) > 2]
        match = next((m for term in terms if (m := re.search(re.escape(term), content, re.I))), None)
        if match is None:
            return content[: window * 2].strip()
        start, end = max(0, match.start() - window), min(len(content), match.end() + window)
        return ("..." if start else "") + content[start:end].strip() + ("..." if end < len(content) else "")

    @staticmethod
    def _doc_id(document: Any) -> int:
        return int(document.id)

    @classmethod
    def _corpus_signature(cls, documents: Iterable[Any]) -> str:
        digest = hashlib.sha256()
        for doc in sorted(documents, key=cls._doc_id):
            digest.update(str(cls._doc_id(doc)).encode())
            digest.update(b"\0")
            digest.update((doc.content or "").encode())
            digest.update(b"\0")
        return digest.hexdigest()

    def rebuild_from_documents(self, documents: Iterable[Any], *, persist: bool = True) -> dict[str, Any]:
        ordered = sorted(documents, key=self._doc_id)
        ids = [self._doc_id(doc) for doc in ordered]
        tokens = [self.preprocess_text(doc.content) for doc in ordered]
        frequencies = [Counter(items) for items in tokens]
        dfs: Counter[str] = Counter()
        for frequency in frequencies:
            dfs.update(frequency.keys())
        signature = self._corpus_signature(ordered)
        with self._lock:
            self._document_ids = ids
            self._tokens = tokens
            self._frequencies = frequencies
            self._document_frequencies = dfs
            self._average_length = sum(map(len, tokens)) / len(tokens) if tokens else 0.0
            self._signature = signature
            self._loaded = True
            if persist:
                self._persist_locked()
            stats = self._stats_locked()
        logger.info(
            "BM25 index rebuilt: documents=%s vocabulary=%s avg_doc_length=%.2f k1=%s b=%s",
            stats["documents"], stats["vocabulary"], stats["average_document_length"], self.K1, self.B,
        )
        return stats

    def rebuild(self, db) -> dict[str, Any]:
        return self.rebuild_for_corpus(db)

    def rebuild_for_corpus(self, db, corpus_id: str | None = None) -> dict[str, Any]:
        from sqlalchemy import select
        from app.db.models import Document
        statement = select(Document)
        if corpus_id is not None:
            statement = statement.where(Document.corpus_id == corpus_id)
        docs = db.execute(statement.order_by(Document.id)).scalars().all()
        return self.rebuild_from_documents(docs)

    def search_db(self, db, query: str, *, top_k: int = 10, min_score: float = 0.0, corpus_id: str | None = None, candidate_document_ids: set[str] | None = None) -> list[dict[str, Any]]:
        from sqlalchemy import select
        from app.db.models import Document
        statement = select(Document)
        if corpus_id is not None:
            statement = statement.where(Document.corpus_id == corpus_id)
        docs = db.execute(statement.order_by(Document.id)).scalars().all()
        signature = self._corpus_signature(docs)
        with self._lock:
            if not self._loaded:
                try:
                    self._load_locked()
                except FileNotFoundError:
                    pass
            loaded_signature = self._signature if self._loaded else None
        if loaded_signature != signature:
            self.rebuild_from_documents(docs)
        by_id = {self._doc_id(doc): doc for doc in docs}
        # Retrieve all scored documents before applying an experimental common
        # pool. Filtering after an already truncated ranking would distort P@K.
        results = self.search(query, top_k=len(docs), min_score=min_score)
        filtered_results = []
        for result in results:
            doc = by_id.get(result.pop("document_id_internal"))
            if doc is None or (candidate_document_ids is not None and doc.external_id not in candidate_document_ids):
                continue
            result.update({"document_id": doc.external_id, "title": doc.title,
                           "snippet": self.build_snippet(doc.content, query), "rank": len(filtered_results) + 1})
            filtered_results.append(result)
            if len(filtered_results) >= top_k:
                break
        logger.info('BM25 query="%s" candidates=%s results=%s top_score=%s', query, len(docs), len(filtered_results), filtered_results[0]["score"] if filtered_results else 0)
        return filtered_results

    def search(self, query: str, *, top_k: int = 10, min_score: float = 0.0) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        query_terms = self.preprocess_text(query)
        if not query_terms:
            return []
        with self._lock:
            if not self._loaded:
                self._load_locked()
            n = len(self._document_ids)
            if not n:
                return []
            avg_len = self._average_length or 1.0
            dfs = self._document_frequencies
            raw_scores: list[tuple[int, float]] = []
            for index, frequency in enumerate(self._frequencies):
                doc_len = len(self._tokens[index])
                score = 0.0
                for term in query_terms:
                    tf = frequency.get(term, 0)
                    if not tf:
                        continue
                    df = dfs.get(term, 0)
                    idf = math.log1p((n - df + 0.5) / (df + 0.5))
                    denominator = tf + self.K1 * (1 - self.B + self.B * doc_len / avg_len)
                    score += idf * (tf * (self.K1 + 1)) / denominator
                if score > 0:
                    raw_scores.append((index, score))
            max_score = max((score for _, score in raw_scores), default=0.0)
            ranked = sorted(raw_scores, key=lambda pair: (-pair[1], self._document_ids[pair[0]]))
            output = []
            for index, raw in ranked:
                score = raw / max_score if max_score else 0.0
                if score < min_score:
                    continue
                output.append({"document_id_internal": self._document_ids[index],
                               "score": round(score, 4), "bm25_score": round(raw, 6),
                               "rank": len(output) + 1})
                if len(output) >= top_k:
                    break
            return output

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._stats_locked(), "loaded": self._loaded,
                    "persisted": (self.index_dir / self.INDEX_FILENAME).exists() and
                                 (self.index_dir / self.METADATA_FILENAME).exists()}

    def _stats_locked(self) -> dict[str, Any]:
        return {"documents": len(self._document_ids), "vocabulary": len(self._document_frequencies),
                "average_document_length": round(self._average_length, 3),
                "matrix_shape": [len(self._document_ids), len(self._document_frequencies)],
                "k1": self.K1, "b": self.B, "ngram_range": [1, 2], "index_dir": str(self.index_dir)}

    def _persist_locked(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = {"document_ids": self._document_ids, "tokens": self._tokens, "signature": self._signature}
        self._atomic_write(self.index_dir / self.INDEX_FILENAME, json.dumps(payload, ensure_ascii=False))
        metadata = {**self._stats_locked(), "format_version": 1, "signature": self._signature}
        self._atomic_write(self.index_dir / self.METADATA_FILENAME, json.dumps(metadata, ensure_ascii=False, indent=2))

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _load_locked(self) -> None:
        payload = json.loads((self.index_dir / self.INDEX_FILENAME).read_text(encoding="utf-8"))
        self._document_ids = [int(value) for value in payload["document_ids"]]
        self._tokens = [[str(token) for token in row] for row in payload["tokens"]]
        self._frequencies = [Counter(row) for row in self._tokens]
        dfs: Counter[str] = Counter()
        for frequency in self._frequencies:
            dfs.update(frequency.keys())
        self._document_frequencies = dfs
        self._average_length = sum(map(len, self._tokens)) / len(self._tokens) if self._tokens else 0.0
        self._signature = payload.get("signature")
        self._loaded = True


bm25_service = BM25Service()
_corpus_services: dict[str, BM25Service] = {}
_corpus_services_lock = threading.RLock()


def get_bm25_service(corpus_id: str) -> BM25Service:
    """Return the persistent BM25 index dedicated to one corpus."""

    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(corpus_id)).strip("-") or "default"
    with _corpus_services_lock:
        service = _corpus_services.get(safe_id)
        if service is None:
            root = Path(os.getenv("BM25_INDEX_DIR", "data/bm25"))
            service = BM25Service(index_dir=root / safe_id)
            _corpus_services[safe_id] = service
        return service

#!/usr/bin/env python3
"""Rebuild NER entities and mentions for the current document corpus.

Document text is not modified. The command clears only the derived NER index
(`entities` and `entity_mentions`) and extracts entities again from the same
`documents.content` used by BM25 and embeddings.
"""

from __future__ import annotations

import argparse
import json

from app.db.database import SessionLocal
from app.services.corpus_service import corpus_service
from app.services.ner_index_service import rebuild_ner_index_for_corpus as rebuild_async


def rebuild_ner_index_for_corpus(db, corpus_id: str, *, concurrency: int = 16, retries: int = 2, grouping_threshold: float | None = None) -> dict[str, int]:
    """Replace only one corpus's derived entity index."""
    # retries is kept for the existing CLI contract; provider errors preserve
    # the prior index instead of deleting it before the extraction succeeds.
    import asyncio
    return asyncio.run(rebuild_async(
        db,
        corpus_id,
        provider=corpus_service.ner_provider(db, corpus_id),
        concurrency=concurrency,
        grouping_threshold=(corpus_service.ner_grouping_threshold(db, corpus_id) if grouping_threshold is None else grouping_threshold),
    ))


def rebuild_ner_index(*, concurrency: int = 16, retries: int = 2, corpus_id: str = "default", grouping_threshold: float | None = None) -> dict[str, int]:
    db = SessionLocal()
    try:
        return rebuild_ner_index_for_corpus(db, corpus_id, concurrency=concurrency, retries=retries, grouping_threshold=grouping_threshold)
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--corpus-id", default="default")
    parser.add_argument("--grouping-threshold", type=float, default=None)
    args = parser.parse_args()
    if args.concurrency < 1 or args.retries < 0:
        parser.error("--concurrency deve ser >= 1 e --retries deve ser >= 0")
    print(json.dumps(rebuild_ner_index(concurrency=args.concurrency, retries=args.retries, corpus_id=args.corpus_id, grouping_threshold=args.grouping_threshold), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

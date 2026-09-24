"""Consistent NER query parsing for the API and benchmark runners."""

from __future__ import annotations

import re
from typing import Any

from app.services.ner_client import NERClient


_IGNORED_TITLE_TOKENS = {
    "qual", "quais", "quando", "onde", "como", "por", "que", "quem",
    "what", "which", "where", "when", "who", "how", "why", "the", "is",
    "a", "o", "as", "os", "de", "da", "do", "das", "dos", "e", "em",
}


def fallback_query_terms(query: str) -> list[str]:
    """Extract explicit title-case/name spans when remote NER finds nothing."""

    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][\wÀ-ÖØ-öø-ÿ-]*", query)
    terms: list[str] = []
    span: list[str] = []
    for token in tokens + [""]:
        title_like = bool(token) and (
            token[0].isupper()
            or token.isupper()
            or any(character.isdigit() for character in token)
        ) and token.casefold() not in _IGNORED_TITLE_TOKENS
        if title_like:
            span.append(token)
            continue
        if span:
            candidate = " ".join(span)
            if candidate not in terms:
                terms.append(candidate)
            for item in span:
                if item not in terms:
                    terms.append(item)
            span = []
    return terms or [query]


async def extract_query_terms(
    query: str,
    client: NERClient | None = None,
) -> tuple[list[str], str | None]:
    """Compatibility wrapper returning only the textual query entities."""

    entities, error = await extract_query_entities(query, client)
    return [str(entity["text"]) for entity in entities], error


async def extract_query_entities(
    query: str,
    client: NERClient | None = None,
) -> tuple[list[dict[str, str | None]], str | None]:
    """Use remote NER first and the explicit-name fallback consistently.

    The fallback does not alter document NER indexing or entity normalization;
    it only keeps query parsing reproducible when the remote model returns no
    entity for a name present in a natural-language question.
    """

    ner_client = client or NERClient()
    try:
        result: dict[str, Any] = await ner_client.extract_entities(query)
        entities: list[dict[str, str | None]] = []
        for label, values in result.get("entidades", {}).items():
            for item in values or []:
                value = str(item.get("entidade") or "").strip()
                entity = {"text": value, "label": str(label).strip().upper() or None}
                if value and entity not in entities:
                    entities.append(entity)
        if entities:
            return entities, None
        return [{"text": term, "label": None} for term in fallback_query_terms(query)], None
    except Exception as exc:
        return (
            [{"text": term, "label": None} for term in fallback_query_terms(query)],
            f"{type(exc).__name__}: {exc}",
        )

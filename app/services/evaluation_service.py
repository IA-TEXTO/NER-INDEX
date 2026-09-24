"""Ground-truth loading and ranking metrics for retrieval experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class EvaluationDatasetError(ValueError):
    """Raised when a relevance-judgement dataset is malformed."""


def restrict_qrels_to_pool(
    qrels: Mapping[str, int], candidate_document_ids: Iterable[Any]
) -> dict[str, int]:
    """Keep only judgments that can be retrieved under the experiment's pool."""
    candidate_ids = {_as_document_id(value) for value in candidate_document_ids}
    return {
        _as_document_id(document_id): int(score)
        for document_id, score in qrels.items()
        if _as_document_id(document_id) in candidate_ids
    }


def _as_document_id(value: Any) -> str:
    document_id = str(value).strip()
    if not document_id:
        raise EvaluationDatasetError("document_id não pode ser vazio")
    return document_id


def load_evaluation_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON benchmark dataset."""

    dataset_path = Path(path)
    try:
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvaluationDatasetError(
            f"Dataset de avaliação não encontrado: {dataset_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise EvaluationDatasetError(
            f"JSON inválido no dataset de avaliação: {dataset_path}"
        ) from exc

    validate_evaluation_dataset(dataset)
    return dataset


def validate_evaluation_dataset(dataset: Mapping[str, Any]) -> None:
    """Validate the public dataset shape and its internal identifiers."""

    if not isinstance(dataset, Mapping):
        raise EvaluationDatasetError("O dataset deve ser um objeto JSON")

    corpus = dataset.get("corpus")
    queries = dataset.get("queries")
    if not isinstance(corpus, list) or not corpus:
        raise EvaluationDatasetError("corpus deve ser uma lista não vazia")
    if not isinstance(queries, list) or not queries:
        raise EvaluationDatasetError("queries deve ser uma lista não vazia")

    corpus_ids: set[str] = set()
    for item in corpus:
        if not isinstance(item, Mapping):
            raise EvaluationDatasetError("Cada item de corpus deve ser um objeto")
        document_id = _as_document_id(item.get("document_id"))
        if document_id in corpus_ids:
            raise EvaluationDatasetError(f"document_id duplicado: {document_id}")
        corpus_ids.add(document_id)
        if not str(item.get("text", "")).strip():
            raise EvaluationDatasetError(f"Texto vazio para o documento {document_id}")

        entities = item.get("entities", [])
        if not isinstance(entities, list):
            raise EvaluationDatasetError(
                f"entities deve ser uma lista no documento {document_id}"
            )
        for entity in entities:
            if not isinstance(entity, Mapping) or not str(entity.get("value", "")).strip():
                raise EvaluationDatasetError(
                    f"Entidade inválida no documento {document_id}"
                )

    query_ids: set[str] = set()
    query_texts: set[str] = set()
    for item in queries:
        if not isinstance(item, Mapping):
            raise EvaluationDatasetError("Cada consulta deve ser um objeto")
        query_id = str(item.get("query_id", "")).strip()
        query_text = str(item.get("text", "")).strip()
        if not query_id or not query_text:
            raise EvaluationDatasetError("Cada consulta precisa de query_id e text")
        if query_id in query_ids:
            raise EvaluationDatasetError(f"query_id duplicado: {query_id}")
        if query_text.casefold() in query_texts:
            raise EvaluationDatasetError(f"Consulta duplicada: {query_text}")
        query_ids.add(query_id)
        query_texts.add(query_text.casefold())

        relevant = item.get("relevant_documents")
        if not isinstance(relevant, list) or not relevant:
            raise EvaluationDatasetError(
                f"A consulta {query_id} precisa de relevant_documents"
            )
        normalized_relevant = [_as_document_id(value) for value in relevant]
        if len(normalized_relevant) != len(set(normalized_relevant)):
            raise EvaluationDatasetError(
                f"Documentos relevantes duplicados na consulta {query_id}"
            )
        unknown = set(normalized_relevant) - corpus_ids
        if unknown:
            raise EvaluationDatasetError(
                f"Consulta {query_id} referencia documentos inexistentes: "
                + ", ".join(sorted(unknown))
            )


def precision_at_k(
    retrieved_document_ids: Iterable[Any],
    relevant_document_ids: Iterable[Any],
    k: int,
) -> float:
    """Return binary Precision@K using K as the denominator.

    If a method returns fewer than K documents, missing ranks count as misses.
    This is the convention needed to compare methods with different score
    thresholds fairly.
    """

    if k <= 0:
        raise ValueError("k deve ser maior que zero")

    retrieved = [_as_document_id(value) for value in retrieved_document_ids]
    relevant = {_as_document_id(value) for value in relevant_document_ids}
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k


def recall_at_k(
    retrieved_document_ids: Iterable[Any],
    relevant_document_ids: Iterable[Any],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k deve ser maior que zero")

    relevant = {_as_document_id(value) for value in relevant_document_ids}
    if not relevant:
        return 0.0
    retrieved = {_as_document_id(value) for value in list(retrieved_document_ids)[:k]}
    return len(retrieved & relevant) / len(relevant)


def evaluate_ranking(
    retrieved_document_ids: Iterable[Any],
    relevant_document_ids: Iterable[Any],
    k: int,
) -> dict[str, Any]:
    """Calculate the per-query metrics used by the experiments page."""

    if k <= 0:
        raise ValueError("k deve ser maior que zero")

    retrieved = [_as_document_id(value) for value in retrieved_document_ids]
    relevant = {_as_document_id(value) for value in relevant_document_ids}
    top_k = retrieved[:k]
    hits = len(set(top_k) & relevant)
    p_at_k = hits / k if k > 0 else 0.0
    r_at_k = hits / len(relevant) if relevant else 0.0
    f1_at_k = (2 * p_at_k * r_at_k / (p_at_k + r_at_k)) if p_at_k + r_at_k else 0.0
    return {
        "k": k,
        "retrieved_at_k": len(top_k),
        "relevant_retrieved_at_k": hits,
        "relevant_documents": len(relevant),
        "precision_at_k": round(p_at_k, 6),
        "recall_at_k": round(r_at_k, 6),
        "f1_at_k": round(f1_at_k, 6),
    }

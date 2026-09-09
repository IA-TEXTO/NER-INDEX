# betindex/app/api/routes/search.py

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import (
    Document,
    Entity,
    EntityMention,
)
from app.services.entity_normalizer import EntityNormalizer
from app.services.ner_client import NERClient
from app.services.tfidf_service import TfidfService

router = APIRouter(
    prefix="/search",
    tags=["Search"],
)

normalizer = EntityNormalizer()
ner_client = NERClient()


@router.get("/text")
async def search_free_text(
    query: str = Query(
        ...,
        description="Texto livre contendo as entidades a serem buscadas",
    ),
    threshold: float = Query(90.0, description="Score mínimo para fuzzy match (0-100)"),
    db: Session = Depends(get_db),
):
    # 1. Passa o texto corrido pelo NER para extrair as entidades.
    ner_result = await ner_client.extract_entities(query)
    entities_from_ner = ner_result.get("entidades", {})

    search_terms = []
    for ent_type, values in entities_from_ner.items():
        for data in values:
            value = data.get("entidade")
            if value and value not in search_terms:
                search_terms.append(value)

    if not search_terms:
        search_terms.append(query)

    candidates = db.execute(select(Entity)).scalars().all()

    resultados_entidades = []
    entity_ids_to_fetch_docs = set()
    entity_match_scores = {}
    matched_entity_details = {}

    # 2. Avalia cada termo identificado pelo NER.
    for term in search_terms:
        normalized_term = normalizer.normalize(term)

        if not normalizer._is_valid(term):
            continue

        matches_oficiais = []
        pesquisas_proximas = []

        for candidate in candidates:
            if not normalizer._is_valid(candidate.value):
                continue

            if candidate.normalized_value == normalized_term:
                matches_oficiais.append(
                    {
                        "id": candidate.id,
                        "tipo": candidate.type,
                        "entidade_banco": candidate.value,
                        "score": 100.0,
                        "metodo": "exact",
                    }
                )
                continue

            details = normalizer.similarity_details(term, candidate.value)
            score = details["score"]
            current_tokens = normalizer._tokens(term)
            candidate_tokens = normalizer._tokens(candidate.value)

            is_valid_match = True
            motivo_rejeicao = None

            if len(current_tokens) == 1 and len(candidate_tokens) == 1 and score < 95:
                is_valid_match = False
                motivo_rejeicao = "palavras_curtas_baixa_pontuacao"
            elif details["method"] in {"token_truncation", "truncation"} and (
                len(current_tokens) < 2 or len(candidate_tokens) < 2
            ):
                is_valid_match = False
                motivo_rejeicao = "truncamento_invalido"
            elif score < threshold:
                is_valid_match = False
                motivo_rejeicao = "score_abaixo_do_threshold"

            if is_valid_match:
                matches_oficiais.append(
                    {
                        "id": candidate.id,
                        "tipo": candidate.type,
                        "entidade_banco": candidate.value,
                        "score": score,
                        "metodo": details["method"],
                    }
                )
            elif score >= 60.0:
                pesquisas_proximas.append(
                    {
                        "id": candidate.id,
                        "tipo": candidate.type,
                        "entidade_banco": candidate.value,
                        "score": score,
                        "metodo": details["method"],
                        "motivo_rejeicao": motivo_rejeicao,
                    }
                )

        matches_oficiais.sort(key=lambda item: item["score"], reverse=True)
        pesquisas_proximas.sort(key=lambda item: item["score"], reverse=True)
        entidade_principal = matches_oficiais[0] if matches_oficiais else None

        resultados_entidades.append(
            {
                "termo_identificado_na_frase": term,
                "entidade_equivalente_no_banco": entidade_principal,
                "pesquisas_proximas": pesquisas_proximas[:10],
            }
        )

        for match in matches_oficiais:
            entity_id = match["id"]
            entity_ids_to_fetch_docs.add(entity_id)
            entity_match_scores[entity_id] = max(
                match["score"],
                entity_match_scores.get(entity_id, 0.0),
            )
            matched_entity_details[entity_id] = {
                "id": entity_id,
                "type": match["tipo"],
                "value": match["entidade_banco"],
                "match_score": round(match["score"], 2),
                "method": match["metodo"],
            }

    if not entity_ids_to_fetch_docs:
        return {
            "texto_original": query,
            "entidades_identificadas_ner": search_terms,
            "resultados_entidades": resultados_entidades,
            "total_documentos": 0,
            "documentos": [],
        }

    # 3. Busca documentos e calcula um score NER explicável.
    mention_rows = db.execute(
        select(EntityMention.document_id, EntityMention.entity_id).where(
            EntityMention.entity_id.in_(entity_ids_to_fetch_docs)
        )
    ).all()

    document_entities = {}
    for document_id, entity_id in mention_rows:
        document_entities.setdefault(document_id, set()).add(entity_id)

    docs = db.execute(
        select(Document).where(Document.id.in_(document_entities))
    ).scalars().all()

    requested_entities = max(len(entity_ids_to_fetch_docs), 1)
    scored_documents = []
    for document in docs:
        matched_ids = document_entities.get(document.id, set())
        coverage = len(matched_ids) / requested_entities
        match_quality = sum(
            entity_match_scores.get(entity_id, 0.0)
            for entity_id in matched_ids
        ) / (100.0 * requested_entities)
        ner_score = round((0.7 * match_quality) + (0.3 * coverage), 4)
        evidence = [
            matched_entity_details[entity_id]
            for entity_id in sorted(matched_ids)
            if entity_id in matched_entity_details
        ]
        scored_documents.append(
            {
                "id": document.external_id,
                "title": document.title,
                "snippet": TfidfService.build_snippet(document.content, query),
                "score": ner_score,
                "matched_entities": evidence,
                "source": "ner",
            }
        )

    scored_documents.sort(
        key=lambda item: (-item["score"], str(item["id"]))
    )
    for rank, document in enumerate(scored_documents, start=1):
        document["rank"] = rank

    return {
        "texto_original": query,
        "entidades_identificadas_ner": search_terms,
        "resultados_entidades": resultados_entidades,
        "total_documentos": len(scored_documents),
        "documentos": scored_documents,
    }

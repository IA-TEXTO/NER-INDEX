"""NER/entity retrieval backed by the explainable EntityIndexScore."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.entity_index_score import entity_index_score
from app.services.ner_client import NERClient
from app.services.ner_query_service import extract_query_entities
from app.services.corpus_service import corpus_service


router = APIRouter(
    prefix="/search",
    tags=["Search"],
)

@router.get("/text")
async def search_free_text(
    query: str = Query(
        ...,
        description="Texto livre contendo as entidades a serem buscadas",
    ),
    threshold: float = Query(85.0, description="Similaridade mínima de entidade (0-100)"),
    corpus_id: str | None = Query(None, description="Corpus persistido; padrão: corpus ativo"),
    db: Session = Depends(get_db),
):
    """Rank documents by entity correspondence, TF and IDF.

    ``threshold`` only accepts a fuzzy entity correspondence. It does not
    alter the EntityScore formula, and NER confidence is never part of either
    candidate selection or scoring.
    """

    selected_corpus_id = corpus_id or corpus_service.active_id(db)
    # Query extraction must use the same label set that produced this corpus.
    query_entities, query_ner_error = await extract_query_entities(
        query, NERClient(corpus_service.ner_provider(db, selected_corpus_id))
    )
    index_result = entity_index_score.search_db(
        db,
        query_entities,
        query_text=query,
        min_similarity=threshold / 100.0,
        corpus_id=selected_corpus_id,
    )

    resultados_entidades = []
    for lookup in index_result["lookup_explanations"]:
        matches = lookup["matches"]
        principal = matches[0] if matches else None
        resultados_entidades.append(
            {
                "termo_identificado_na_frase": lookup["query_entity"]["text"],
                "label_consulta": lookup["query_entity"]["label"],
                "entidade_equivalente_no_banco": principal,
                "pesquisas_proximas": matches[1:10],
            }
        )

    documents = index_result["documents"]
    return {
        "texto_original": query,
        "corpus_id": selected_corpus_id,
        "entidades_identificadas_ner": [entity["text"] for entity in query_entities],
        "entidades_consulta": index_result["query_entities"],
        "resultados_entidades": resultados_entidades,
        "total_documentos": len(documents),
        "documentos": documents,
        "entity_score_configuration": {
            "formula": "EntityScore = sum(similarity_score * tf * idf) / query_entity_count",
            "idf_formula": "idf = log(total_documents / document_frequency)",
            "min_similarity": index_result["min_similarity"],
            "corpus_size": index_result["corpus_size"],
            "score_normalization": index_result.get(
                "score_normalization",
                "entity_score / (1 + entity_score)",
            ),
            "uses_ner_confidence": False,
        },
        "query_ner_error": query_ner_error,
    }

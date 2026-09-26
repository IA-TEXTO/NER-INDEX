import os
import json
import csv
import math
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.services.evaluation_service import EvaluationDatasetError, load_evaluation_dataset
from app.db.database import get_db
from app.db.models import Corpus, Document, Entity, EntityMention
from app.services.bm25_service import get_bm25_service
from app.services.corpus_service import corpus_service
from app.services.lexical_index_service import rebuild_lexical
from app.services.tfidf_service import get_tfidf_service
from app.services.embedding_service import get_embedding_service
from app.services.experiment_archive_service import ExperimentArchiveService
from app.services.ner_client import MODELS
from app.db.migrations import move_corpus_index_files
from scripts.parameter_sweep import EVALUATION_NER_PROVIDER


router = APIRouter(
    prefix="/experiments",
    tags=["Experiments"],
)


class DatasetImportRequest(BaseModel):
    rebuild_embeddings: bool = True


class ArchivedRunImportRequest(BaseModel):
    run_id: str
    activate: bool = True
    lexical_method: Literal["bm25"] = "bm25"


class InteractiveRunSaveRequest(BaseModel):
    """Results calculated by the UI from real API retrieval calls."""

    name: str = Field(min_length=1, max_length=160)
    dataset: str = Field(default="BertIndex")
    corpus_id: str | None = Field(default=None, max_length=100)
    top_k: int = Field(10, ge=1, le=1000)
    config: dict[str, Any] = Field(default_factory=dict)
    summary: list[dict[str, Any]] = Field(default_factory=list)
    per_query: list[dict[str, Any]] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list, max_length=100000)
    sweep: list[dict[str, Any]] = Field(default_factory=list)
    queries_data: list[dict[str, Any]] = Field(default_factory=list)
    qrels_data: list[dict[str, Any]] = Field(default_factory=list)
    candidate_pool_size: int = Field(default=0, ge=0)
    ner_comparable: bool = False


class FullParameterSweepRequest(BaseModel):
    corpus_id: str = Field(min_length=1, max_length=100)
    lexical_method: Literal["bm25", "tfidf"] = "bm25"


_full_sweep_jobs: dict[str, dict[str, Any]] = {}
_full_sweep_jobs_lock = threading.RLock()


def _dataset_path() -> Path:
    return Path(
        os.getenv(
            "EXPERIMENT_DATASET_PATH",
            "experiments/datasets/legal_retrieval_benchmark.json",
        )
    )


def _runs_root() -> Path:
    return Path(os.getenv("EXPERIMENT_RUNS_PATH", "experiments/runs"))


def _reports_root() -> Path:
    return Path(os.getenv("EXPERIMENT_REPORTS_PATH", "reports"))


def _full_sweep_output_dir(job_id: str) -> Path:
    now = datetime.now()
    return (
        _runs_root()
        / now.strftime("%Y-%m-%d")
        / now.strftime("%H-%M-%S")
        / f"full-parameter-sweep-{job_id}"
    )


def _set_full_sweep_job(job_id: str, **changes: Any) -> None:
    with _full_sweep_jobs_lock:
        _full_sweep_jobs[job_id] = {**_full_sweep_jobs[job_id], **changes}


def _run_full_parameter_sweep_job(
    job_id: str,
    source_dir: Path,
    output_dir: Path,
    corpus_id: str,
    lexical_method: str,
) -> None:
    """Run outside the request lifecycle; NER reindexing can take minutes."""

    _set_full_sweep_job(job_id, status="running", started_at=datetime.now().isoformat(), message="Preparando o sweep.")

    def on_progress(grouping_threshold: int, completed: int, total: int, stage: str) -> None:
        _set_full_sweep_job(
            job_id,
            progress=math.floor(completed * 100 / total),
            current_grouping_threshold=grouping_threshold,
            completed_grouping_runs=completed,
            total_grouping_runs=total,
            message=f"{stage}: agrupamento NER em {grouping_threshold}% ({completed}/{total}).",
        )

    try:
        from scripts.run_full_parameter_sweep import run_sweep

        report = run_sweep(
            source_dir,
            output_dir,
            corpus_id=corpus_id,
            lexical_method=lexical_method,
            progress_callback=on_progress,
        )
    except Exception as exc:
        _set_full_sweep_job(
            job_id,
            status="failed",
            finished_at=datetime.now().isoformat(),
            message=f"{type(exc).__name__}: {exc}",
        )
        return
    _set_full_sweep_job(
        job_id,
        status="completed",
        progress=100,
        finished_at=datetime.now().isoformat(),
        message="Sweep concluído.",
        configuration_count=report["configuration_count"],
    )


def _benchmark_source(run_id: str) -> tuple[Path, str, str]:
    dataset_dir = Path(run_id).name
    sources = {
        "quati": (Path("data/benchmarks/quati_entity"), "Quati-entity-queries", "quati_bm25"),
        "quati_bm25": (Path("data/benchmarks/quati_entity"), "Quati-entity-queries-BM25", "quati_bm25"),
        "quati_entity_index_score": (Path("data/benchmarks/quati_entity"), "Quati-entity-queries-BM25", "quati_bm25"),
        "quati_entity_score_saturated": (Path("data/benchmarks/quati_entity"), "Quati-entity-queries-BM25", "quati_bm25"),
        "dbpedia_entity": (Path("data/benchmarks/dbpedia_entity"), "DBpedia-Entity-v2-dev", "dbpedia_entity"),
        "ulysses_rf": (Path("data/benchmarks/ulysses_rf"), "Ulysses-RFCorpus", "ulysses_rf"),
    }
    source = sources.get(dataset_dir)
    if source is None:
        raise HTTPException(status_code=400, detail="Dataset da execução não possui importador seguro.")
    source_dir, dataset_id, corpus_id = source
    if not (source_dir / "corpus.jsonl").exists():
        raise HTTPException(status_code=503, detail=f"Corpus do experimento não encontrado: {source_dir}")
    return source_dir, dataset_id, corpus_id


def _importable_corpora() -> dict[str, dict[str, Any]]:
    return {
        "ulysses_rf": {
            "dataset": "Ulysses-RFCorpus",
            "source_dir": Path("data/benchmarks/ulysses_rf"),
            "description": "Projetos legislativos da Câmara dos Deputados selecionados pelos julgamentos de relevance feedback.",
        },
    }


def _evaluation_corpora() -> dict[str, dict[str, Any]]:
    """Protocols whose queries and qrels can be replayed from a saved corpus.

    A corpus and its evaluation protocol are separate concerns: the database
    stores the documents and indexes, while the versioned CSV files preserve
    the queries and relevance judgments used to calculate the metrics.
    """

    return {
        "quati_bm25": {
            "dataset": "Quati-entity-queries-BM25",
            "source_dir": Path("data/benchmarks/quati_entity"),
            "description": "Consultas em português com julgamentos de relevância e pool comum para NER, BM25, Hybrid e embeddings.",
        },
        **_importable_corpora(),
    }


def _corpus_payload(
    corpus_id: str,
    metadata: dict[str, Any] | None = None,
    *,
    include_details: bool = True,
) -> dict[str, Any]:
    corpus = _evaluation_corpora().get(corpus_id)
    if corpus is None:
        raise HTTPException(status_code=404, detail="Corpus experimental não encontrado.")
    source_dir: Path = corpus["source_dir"]
    manifest = _read_json(source_dir / "selection_manifest.json", {})
    queries = _read_csv(source_dir / "queries.csv")
    qrels = _read_csv(source_dir / "qrels.csv")
    return {
        "id": corpus_id,
        "dataset": corpus["dataset"],
        "description": corpus["description"],
        "ready": (source_dir / "corpus.jsonl").exists(),
        "documents": manifest.get("corpus_documents", 0),
        "queries": len(queries),
        "qrels": len(qrels),
        "metadata": metadata or manifest,
        "queries_data": ([{"query_id": row.get("ID", ""), "text": row.get("TEXT", "")} for row in queries] if include_details else []),
        "qrels_data": ([
            {"query_id": row.get("QUERY_ID", ""), "document_id": row.get("DOC_ID", ""), "score": int(row.get("SCORE", "0") or 0)}
            for row in qrels
        ] if include_details else []),
    }


def _activation_payload(db: Session, corpus_id: str, *, reused: bool = False) -> dict[str, Any]:
    corpus = db.get(Corpus, corpus_service.normalize_id(corpus_id))
    if corpus is None:
        raise HTTPException(status_code=404, detail="Corpus não encontrado no banco.")
    documents = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus.id)) or 0)
    indexes = _index_state(db, corpus.id, documents=documents)
    return {
        "corpus_id": corpus.id,
        "dataset": corpus.title,
        "documents": documents,
        "active": bool(corpus.is_active),
        "reused": reused,
        "indexes": indexes,
    }


def _persisted_document_count(service: Any) -> int | None:
    """Read index metadata without loading a full lexical/vector index."""

    try:
        metadata_path = service.index_dir / service.METADATA_FILENAME
        return int(_read_json(metadata_path, {}).get("documents"))
    except (TypeError, ValueError, AttributeError):
        return None


def _index_state(db: Session, corpus_id: str, *, documents: int | None = None) -> dict[str, bool]:
    """Return whether the three persisted representations match this corpus."""

    if documents is None:
        documents = int(db.scalar(
            select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)
        ) or 0)
    if documents == 0:
        return {"ner": True, "bm25": True, "embeddings": True}

    mentions = int(db.scalar(
        select(func.count()).select_from(EntityMention)
        .join(Document, EntityMention.document_id == Document.id)
        .where(Document.corpus_id == corpus_id)
    ) or 0)
    lexical_method = corpus_service.lexical_method(db, corpus_id)
    lexical = get_tfidf_service(corpus_id) if lexical_method == "tfidf" else get_bm25_service(corpus_id)
    embeddings = get_embedding_service(corpus_id)
    lexical_persisted = bool(lexical.status().get("persisted"))
    embeddings_persisted = bool(embeddings.status()["persisted"])
    return {
        # A non-empty corpus without mentions has never passed through the
        # entity indexer. A corpus may legitimately contain documents without
        # entities, but a complete corpus will still have at least one mention.
        "ner": mentions > 0,
        # The public key remains `bm25` for API compatibility, but represents
        # the corpus-configured lexical index (BM25 or TF-IDF).
        "bm25": lexical_persisted and _persisted_document_count(lexical) == documents,
        "embeddings": embeddings_persisted and _persisted_document_count(embeddings) == documents,
    }


def _ensure_missing_indexes(db: Session, corpus_id: str) -> tuple[dict[str, bool], list[str]]:
    """Build only representations absent from a persisted corpus.

    This keeps activation cheap for a ready corpus while making an incomplete
    corpus safe to select from the Experiments page.
    """

    state = _index_state(db, corpus_id)
    rebuilt: list[str] = []
    try:
        if not state["ner"]:
            from scripts.rebuild_ner_index import rebuild_ner_index_for_corpus

            rebuild_ner_index_for_corpus(db, corpus_id, concurrency=16, retries=2)
            rebuilt.append("ner")
        if not state["bm25"]:
            method, _ = rebuild_lexical(db, corpus_id)
            rebuilt.append(method)
        if not state["embeddings"]:
            get_embedding_service(corpus_id).rebuild_for_corpus(db, corpus_id)
            rebuilt.append("embeddings")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Não foi possível completar os índices do corpus: {exc}") from exc
    return _index_state(db, corpus_id), rebuilt


def _evaluation_activation_payload(db: Session, corpus_id: str, *, reused: bool = False) -> dict[str, Any]:
    """Return an active corpus plus its reusable query/qrel protocol, if any."""

    normalized_id = corpus_service.normalize_id(corpus_id)
    activation = _activation_payload(db, normalized_id, reused=reused)
    if normalized_id not in _evaluation_corpora():
        return activation
    stored = db.get(Corpus, normalized_id)
    metadata = json.loads(stored.metadata_json or "{}") if stored is not None else {}
    if not metadata.get("ner_document_ids"):
        candidate_ids = [str(value) for value in db.execute(
            select(Document.external_id)
            .join(EntityMention, EntityMention.document_id == Document.id)
            .where(Document.corpus_id == normalized_id)
            .distinct()
            .order_by(Document.external_id)
        ).scalars()]
        metadata.update({
            "corpus_id": normalized_id,
            "candidate_documents": len(candidate_ids),
            "ner_document_ids": candidate_ids,
            "ner_comparable": bool(candidate_ids),
        })
        if stored is not None:
            stored.metadata_json = json.dumps(metadata, ensure_ascii=False)
            db.commit()
    payload = _corpus_payload(normalized_id, metadata)
    payload.update(activation)
    payload["candidate_pool_size"] = int(metadata.get("candidate_documents", 0))
    payload["ner_comparable"] = bool(metadata.get("ner_comparable"))
    return payload


def _collection_payload(db: Session, item: dict[str, Any]) -> dict[str, Any]:
    """Small catalog entry for the UI; never send the full candidate ID list."""

    corpus_id = str(item["id"])
    metadata = item.get("metadata") or {}
    source = _evaluation_corpora().get(corpus_id)
    queries = _read_csv(source["source_dir"] / "queries.csv") if source else []
    qrels = _read_csv(source["source_dir"] / "qrels.csv") if source else []
    indexes = _index_state(db, corpus_id, documents=int(item["documents"]))
    return {
        "id": corpus_id,
        "title": item["title"],
        "description": item.get("description") or "",
        "active": bool(item["active"]),
        "lexical_method": corpus_service.lexical_method(db, corpus_id),
        "documents": int(item["documents"]),
        "entities": int(item["entities"]),
        "mentions": int(item["mentions"]),
        "indexes": indexes,
        "ready_for_experiment": bool(queries and qrels and all(indexes.values())),
        "queries": len(queries),
        "qrels": len(qrels),
        "candidate_pool_size": int(metadata.get("candidate_documents", 0)),
        "ner_comparable": bool(metadata.get("ner_comparable", False)),
    }


def _adopt_legacy_default_if_matching(db: Session, corpus_id: str, corpus: dict[str, Any]) -> dict[str, Any] | None:
    """Preserve an already-indexed Ulysses collection imported before corpus isolation.

    The original importer used the only available collection, now named
    ``default``.  A matching document count lets this upgrade relabel that
    collection and move its artifacts without making 8,570 NER calls again.
    """

    if corpus_id != "ulysses_rf" or db.get(Corpus, corpus_id) is not None:
        return None
    legacy_count = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == "default")) or 0)
    expected_count = int(_read_json(corpus["source_dir"] / "selection_manifest.json", {}).get("corpus_documents", 0))
    if not legacy_count or legacy_count != expected_count:
        return None
    metadata = _read_json(corpus["source_dir"] / "selection_manifest.json", {})
    corpus_service.get_or_create(
        db,
        corpus_id,
        title=corpus["dataset"],
        description=corpus["description"],
        metadata=metadata,
    )
    db.execute(update(Document).where(Document.corpus_id == "default").values(corpus_id=corpus_id))
    db.execute(update(Entity).where(Entity.corpus_id == "default").values(corpus_id=corpus_id))
    db.execute(update(Corpus).where(Corpus.id == "default").values(is_active=False))
    db.execute(update(Corpus).where(Corpus.id == corpus_id).values(is_active=True))
    db.commit()
    move_corpus_index_files("default", corpus_id)
    candidate_ids = [str(value) for value in db.execute(
        select(Document.external_id).join(EntityMention, EntityMention.document_id == Document.id)
        .where(Document.corpus_id == corpus_id).distinct().order_by(Document.external_id)
    ).scalars()]
    metadata = {**metadata, "corpus_id": corpus_id, "candidate_documents": len(candidate_ids), "ner_document_ids": candidate_ids,
                "ner_comparable": bool(candidate_ids), "adopted_legacy_default": True}
    adopted = db.get(Corpus, corpus_id)
    if adopted is not None:
        adopted.metadata_json = json.dumps(metadata, ensure_ascii=False)
        db.commit()
    return metadata


def _safe_run_path(run_id: str) -> tuple[str, Path]:
    relative = Path(run_id)
    root = _runs_root().resolve()
    candidate = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Identificador de execução inválido.")
    if not candidate.is_dir():
        raise HTTPException(status_code=404, detail="Execução arquivada não encontrada.")
    return "/".join(relative.parts), candidate


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=503, detail=f"Arquivo inválido: {path.name}") from exc


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_archived_run(run_id: str, *, include_details: bool = True) -> dict[str, Any]:
    normalized_id, run_dir = _safe_run_path(run_id)
    benchmark = _read_json(run_dir / "benchmark_results.json")
    if not benchmark:
        raise HTTPException(status_code=404, detail="A execução não possui resultados de benchmark.")
    sweep = _read_json(run_dir / "hybrid_weight_sweep.json", {})
    metadata = _read_json(run_dir / "import_metadata.json", benchmark.get("import", {}))
    selection = _read_json(run_dir / "selection_manifest.json", {})
    queries_data = _read_csv(run_dir / "queries.csv")
    qrels = _read_csv(run_dir / "qrels.csv")
    parts = normalized_id.split("/")
    result: dict[str, Any] = {
        "id": normalized_id,
        "date": parts[0] if len(parts) > 0 else None,
        "time": parts[1] if len(parts) > 1 else None,
        "dataset": benchmark.get("benchmark", parts[-1]),
        "corpus_id": benchmark.get("corpus_id") or metadata.get("corpus_id"),
        "top_k": benchmark.get("top_k"),
        "queries": benchmark.get("queries", 0),
        "qrels": benchmark.get("qrels", 0),
        "candidate_pool_size": benchmark.get("candidate_pool_size", 0),
        "ner_comparable": benchmark.get("ner_comparable", False),
        "metrics": benchmark.get("metrics", {}),
        "sweep": sweep,
        "metadata": metadata,
        "selection": selection,
        "queries_data": [
            {"query_id": row.get("ID", ""), "text": row.get("TEXT", "")}
            for row in queries_data
        ],
        "qrels_data": [
            {
                "query_id": row.get("QUERY_ID", ""),
                "document_id": row.get("DOC_ID", ""),
                "score": int(row.get("SCORE", "0") or 0),
            }
            for row in qrels
        ],
    }
    if include_details:
        result["per_query"] = benchmark.get("per_query", [])
        report_path = _reports_root() / Path(*parts) / "relatorio.md"
        result["report"] = report_path.read_text(encoding="utf-8") if report_path.exists() else None
    return result


def _validate_bm25_run_against_source(run_id: str, run_dir: Path, source_dir: Path) -> None:
    """Prevent activating a legacy TF-IDF run under the BM25 protocol."""
    metadata = _read_json(run_dir / "import_metadata.json", {})
    benchmark = _read_json(run_dir / "benchmark_results.json", {})
    lexical_method = str(metadata.get("lexical_method", benchmark.get("lexical_method", ""))).lower()
    if "bm25" not in lexical_method:
        raise HTTPException(
            status_code=409,
            detail="Esta execução foi produzida com outro método lexical; importe uma execução arquivada BM25.",
        )

    run_queries = _read_csv(run_dir / "queries.csv")
    run_qrels = _read_csv(run_dir / "qrels.csv")
    source_queries = _read_csv(source_dir / "queries.csv")
    source_qrels = _read_csv(source_dir / "qrels.csv")
    if not run_queries or not run_qrels or not source_queries or not source_qrels:
        raise HTTPException(status_code=409, detail="A execução e o dataset precisam conter queries.csv e qrels.csv.")

    def query_pairs(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
        return {(row.get("ID", "").strip(), row.get("TEXT", "").strip()) for row in rows}

    def qrel_triples(rows: list[dict[str, str]]) -> set[tuple[str, str, int]]:
        try:
            return {
                (row.get("QUERY_ID", "").strip(), row.get("DOC_ID", "").strip(), int(row.get("SCORE", "0") or 0))
                for row in rows
            }
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="Qrels contém score inválido.") from exc

    if query_pairs(run_queries) != query_pairs(source_queries):
        raise HTTPException(status_code=409, detail="As consultas arquivadas não correspondem ao dataset que seria ativado.")
    if qrel_triples(run_qrels) != qrel_triples(source_qrels):
        raise HTTPException(status_code=409, detail="Os qrels arquivados não correspondem ao dataset que seria ativado.")


@router.get("/dataset")
def get_experiment_dataset():
    """Return the versioned benchmark used by the Experiments page."""

    try:
        return load_evaluation_dataset(_dataset_path())
    except EvaluationDatasetError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/dataset/import")
def import_experiment_dataset(request: DatasetImportRequest, db: Session = Depends(get_db)):
    """Index the benchmark corpus before running a comparison."""

    try:
        from scripts.import_experiment_dataset import import_dataset

        stats = import_dataset(
            _dataset_path(),
            rebuild_embeddings=request.rebuild_embeddings,
        )
        corpus_service.activate(db, stats["corpus_id"])
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível indexar o dataset de experimento: {exc}",
        ) from exc

    return {
        "status": "ok",
        "dataset": str(_dataset_path()),
        "indexed": stats,
    }


@router.get("/corpora")
def list_importable_corpora():
    """List complete external corpora that can be activated from the UI."""

    return {"corpora": [
        _corpus_payload(corpus_id, include_details=False)
        for corpus_id in _importable_corpora()
    ]}


@router.get("/collections")
def list_persisted_collections(db: Session = Depends(get_db)):
    """List the isolated corpora already stored in PostgreSQL."""

    return {
        "corpora": [
            _collection_payload(db, item)
            for item in corpus_service.list(db)
            if int(item["documents"]) > 0
        ],
        "active_corpus_id": corpus_service.active_id(db),
    }


@router.get("/full-parameter-sweep/options")
def full_parameter_sweep_options():
    """List the versioned query/qrel protocols available to the sweep UI."""

    return {
        "benchmarks": [
            {
                "id": benchmark_id,
                "dataset": item["dataset"],
                "description": item["description"],
                "ready": (item["source_dir"] / "queries.csv").exists() and (item["source_dir"] / "qrels.csv").exists(),
            }
            for benchmark_id, item in _evaluation_corpora().items()
        ]
    }


@router.post("/full-parameter-sweep", status_code=202)
def start_full_parameter_sweep(
    request: FullParameterSweepRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Start the 150-configuration mean-P@K NER/lexical sweep for a corpus."""

    corpus_id = corpus_service.normalize_id(request.corpus_id)
    model = MODELS.get(EVALUATION_NER_PROVIDER)
    if model is None or model.provider != "huggingface":
        raise HTTPException(status_code=503, detail="O modelo BERTimbau LeNER-Br não está disponível para o sweep.")
    if db.get(Corpus, corpus_id) is None:
        raise HTTPException(status_code=404, detail="Corpus selecionado não existe no banco.")
    documents = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)) or 0)
    if not documents:
        raise HTTPException(status_code=409, detail="O corpus selecionado não possui documentos.")
    # The P@K protocol is meaningful only against the qrels that belong to this exact
    # persisted corpus. Do not let the UI accidentally pair another corpus
    # with an unrelated benchmark protocol.
    protocol = _evaluation_corpora().get(corpus_id)
    if protocol is None:
        raise HTTPException(status_code=409, detail="O corpus selecionado não possui consultas e qrels para a avaliação P@K.")
    source_dir: Path = protocol["source_dir"]
    if not (source_dir / "queries.csv").exists() or not (source_dir / "qrels.csv").exists():
        raise HTTPException(status_code=503, detail="O protocolo selecionado não possui queries.csv e qrels.csv.")
    with _full_sweep_jobs_lock:
        active = next((job for job in _full_sweep_jobs.values() if job["status"] in {"queued", "running"}), None)
        if active is not None:
            raise HTTPException(status_code=409, detail="Já existe um sweep completo em execução.")
        try:
            _, lexical_stats = rebuild_lexical(db, corpus_id, request.lexical_method)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Não foi possível preparar o índice lexical selecionado: {exc}") from exc
        # The regular Search page reads the active corpus. Activating the exact
        # corpus only after the job is accepted makes its subsequent search use
        # the same documents without changing state for a rejected request.
        corpus_service.activate(db, corpus_id)
        job_id = uuid.uuid4().hex[:12]
        output_dir = _full_sweep_output_dir(job_id)
        _full_sweep_jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "corpus_id": corpus_id,
            "benchmark_id": corpus_id,
            "benchmark": protocol["dataset"],
            "lexical_method": request.lexical_method,
            "lexical_index": lexical_stats,
            "ner_provider": EVALUATION_NER_PROVIDER,
            "ner_model": model.name,
            "top_k": 10,
            "configuration_count": 150,
            "completed_grouping_runs": 0,
            "total_grouping_runs": 6,
            "output_dir": str(output_dir),
            "message": "Sweep enfileirado.",
        }
    background_tasks.add_task(
        _run_full_parameter_sweep_job,
        job_id,
        source_dir,
        output_dir,
        corpus_id,
        request.lexical_method,
    )
    return _full_sweep_jobs[job_id]


@router.get("/full-parameter-sweep/{job_id}")
def full_parameter_sweep_status(job_id: str):
    with _full_sweep_jobs_lock:
        job = _full_sweep_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Execução do sweep não encontrada.")
        return dict(job)


@router.get("/full-parameter-sweep/{job_id}/results")
def full_parameter_sweep_results(job_id: str):
    """Return the persisted full report only after its background job finishes."""

    with _full_sweep_jobs_lock:
        job = _full_sweep_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Execução do sweep não encontrada.")
        if job["status"] != "completed":
            raise HTTPException(status_code=409, detail="O sweep ainda não foi concluído.")
        report_path = Path(job["output_dir"]) / "full_parameter_sweep.json"
    report = _read_json(report_path)
    if not report:
        raise HTTPException(status_code=404, detail="Relatório do sweep não encontrado.")
    return report


@router.post("/corpora/{corpus_id}/activate")
def activate_corpus(corpus_id: str, db: Session = Depends(get_db)):
    """Select a corpus and complete only indexes missing from disk/database."""

    try:
        normalized_id = corpus_service.normalize_id(corpus_id)
        if db.get(Corpus, normalized_id) is None:
            raise LookupError("Corpus não encontrado.")
        _, rebuilt = _ensure_missing_indexes(db, normalized_id)
        corpus_service.activate(db, normalized_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    activation = _evaluation_activation_payload(db, normalized_id, reused=not bool(rebuilt))
    activation["indexes_completed"] = rebuilt
    return {"status": "ok", "activation": activation}


@router.post("/corpora/{corpus_id}/reindex")
def reindex_corpus(corpus_id: str, db: Session = Depends(get_db)):
    """Explicitly rebuild NER, the configured lexical index and embeddings."""

    normalized_id = corpus_service.normalize_id(corpus_id)
    if db.get(Corpus, normalized_id) is None:
        raise HTTPException(status_code=404, detail="Corpus não encontrado no banco.")
    try:
        from scripts.rebuild_ner_index import rebuild_ner_index_for_corpus

        ner = rebuild_ner_index_for_corpus(db, normalized_id, concurrency=16, retries=2)
        lexical_method, lexical = rebuild_lexical(db, normalized_id)
        embeddings = get_embedding_service(normalized_id).rebuild_for_corpus(db, normalized_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Não foi possível reindexar o corpus: {exc}") from exc
    return {"status": "ok", "corpus_id": normalized_id, "lexical_method": lexical_method, "reindexed": {"ner": ner, "lexical": lexical, "embeddings": embeddings}}


@router.post("/corpora/{corpus_id}/import")
def import_corpus(corpus_id: str, db: Session = Depends(get_db)):
    """Activate a prepared corpus in the API database and build all indexes."""

    corpus = _importable_corpora().get(corpus_id)
    if corpus is None:
        raise HTTPException(status_code=404, detail="Corpus experimental não encontrado.")
    source_dir: Path = corpus["source_dir"]
    if not (source_dir / "corpus.jsonl").exists():
        raise HTTPException(status_code=503, detail="Corpus ainda não foi preparado no servidor.")
    stored_id = corpus_service.normalize_id(corpus_id)
    adopted_metadata = _adopt_legacy_default_if_matching(db, stored_id, corpus)
    if adopted_metadata is not None:
        return {"status": "ok", "activation": _evaluation_activation_payload(db, stored_id, reused=True)}
    stored_documents = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == stored_id)) or 0)
    if db.get(Corpus, stored_id) is not None and stored_documents:
        corpus_service.activate(db, stored_id)
        return {"status": "ok", "activation": _evaluation_activation_payload(db, stored_id, reused=True)}
    try:
        from scripts.import_normalized_benchmark import import_benchmark

        metadata = import_benchmark(
            source_dir,
            dataset_id=corpus["dataset"],
            corpus_id=stored_id,
            ner_concurrency=16,
            ner_retries=2,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Não foi possível importar o corpus: {exc}") from exc
    corpus_service.activate(db, stored_id)
    return {"status": "ok", "activation": _evaluation_activation_payload(db, stored_id)}


@router.post("/runs")
def save_interactive_run(request: InteractiveRunSaveRequest, db: Session = Depends(get_db)):
    """Archive a completed UI experiment with its report and raw evidence."""

    payload = request.model_dump()
    payload["corpus_id"] = corpus_service.normalize_id(
        request.corpus_id or corpus_service.active_id(db)
    )
    if db.get(Corpus, payload["corpus_id"]) is None:
        raise HTTPException(status_code=404, detail="Corpus do experimento não existe no banco.")
    payload["config"] = {
        **payload.get("config", {}),
        "ner_grouping_threshold": corpus_service.ner_grouping_threshold(db, payload["corpus_id"]),
    }
    try:
        saved = ExperimentArchiveService(_runs_root(), _reports_root()).save(payload)
        return _load_archived_run(saved["run_id"])
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"Não foi possível arquivar o experimento: {exc}") from exc


@router.get("/runs")
def list_archived_runs():
    """List only completed, persisted benchmark runs available to the UI."""

    root = _runs_root()
    if not root.exists():
        return {"runs": []}

    runs = []
    for result_path in sorted(root.glob("*/*/*/benchmark_results.json")):
        run_dir = result_path.parent
        run_id = str(run_dir.relative_to(root))
        loaded = _load_archived_run(run_id, include_details=False)
        runs.append(loaded)
    return {"runs": runs}


@router.get("/runs/{run_id:path}")
def get_archived_run(run_id: str):
    """Return a persisted benchmark run without rebuilding or changing the DB."""

    return _load_archived_run(run_id)


@router.post("/runs/import")
def import_archived_run(request: ArchivedRunImportRequest, db: Session = Depends(get_db)):
    """Load a saved run and activate its exact corpus/index set for replay."""

    result = _load_archived_run(request.run_id)
    if not request.activate:
        result["activation"] = {"status": "skipped"}
        return result

    try:
        from scripts.import_normalized_benchmark import import_benchmark

        saved_corpus_id = result.get("corpus_id")
        if saved_corpus_id and db.get(Corpus, corpus_service.normalize_id(str(saved_corpus_id))) is not None:
            corpus_id = corpus_service.normalize_id(str(saved_corpus_id))
            _, rebuilt = _ensure_missing_indexes(db, corpus_id)
            corpus_service.activate(db, corpus_id)
            activation = _evaluation_activation_payload(db, corpus_id, reused=not bool(rebuilt))
            activation["indexes_completed"] = rebuilt
            result["activation"] = {
                "status": "ok",
                "dataset": result.get("dataset"),
                "lexical_method": request.lexical_method,
                **activation,
            }
            return result

        source_dir, dataset_id, corpus_id = _benchmark_source(request.run_id)
        _, run_dir = _safe_run_path(request.run_id)
        _validate_bm25_run_against_source(request.run_id, run_dir, source_dir)
        corpus_id = corpus_service.normalize_id(corpus_id)
        stored_documents = int(db.scalar(select(func.count()).select_from(Document).where(Document.corpus_id == corpus_id)) or 0)
        if db.get(Corpus, corpus_id) is not None and stored_documents:
            _, rebuilt = _ensure_missing_indexes(db, corpus_id)
            corpus_service.activate(db, corpus_id)
            activation = _evaluation_activation_payload(db, corpus_id, reused=not bool(rebuilt))
            activation["indexes_completed"] = rebuilt
            result["activation"] = {
                "status": "ok",
                "dataset": dataset_id,
                "lexical_method": request.lexical_method,
                **activation,
            }
            return result
        result["activation"] = {
            "status": "ok",
            "dataset": dataset_id,
            "lexical_method": request.lexical_method,
            "indexes": import_benchmark(
                source_dir,
                dataset_id=dataset_id,
                corpus_id=corpus_id,
                ner_concurrency=16,
                ner_retries=1,
            ),
        }
        corpus_service.activate(db, corpus_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível ativar o corpus da execução: {exc}",
        ) from exc
    return result

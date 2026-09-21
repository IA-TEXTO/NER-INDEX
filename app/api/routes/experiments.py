import os
import json
import csv
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.evaluation_service import EvaluationDatasetError, load_evaluation_dataset


router = APIRouter(
    prefix="/experiments",
    tags=["Experiments"],
)


class DatasetImportRequest(BaseModel):
    rebuild_embeddings: bool = True


class ArchivedRunImportRequest(BaseModel):
    run_id: str
    activate: bool = True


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


def _benchmark_source(run_id: str) -> tuple[Path, str]:
    dataset_dir = Path(run_id).name
    sources = {
        "quati": (Path("data/benchmarks/quati_entity"), "Quati-entity-queries"),
        "dbpedia_entity": (Path("data/benchmarks/dbpedia_entity"), "DBpedia-Entity-v2-dev"),
    }
    source = sources.get(dataset_dir)
    if source is None:
        raise HTTPException(status_code=400, detail="Dataset da execução não possui importador seguro.")
    source_dir, dataset_id = source
    if not (source_dir / "corpus.jsonl").exists():
        raise HTTPException(status_code=503, detail=f"Corpus do experimento não encontrado: {source_dir}")
    return source_dir, dataset_id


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


@router.get("/dataset")
def get_experiment_dataset():
    """Return the versioned benchmark used by the Experiments page."""

    try:
        return load_evaluation_dataset(_dataset_path())
    except EvaluationDatasetError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/dataset/import")
def import_experiment_dataset(request: DatasetImportRequest):
    """Index the benchmark corpus before running a comparison."""

    try:
        from scripts.import_experiment_dataset import import_dataset

        stats = import_dataset(
            _dataset_path(),
            rebuild_embeddings=request.rebuild_embeddings,
        )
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
def import_archived_run(request: ArchivedRunImportRequest):
    """Load a saved run and activate its exact corpus/index set for replay."""

    result = _load_archived_run(request.run_id)
    if not request.activate:
        result["activation"] = {"status": "skipped"}
        return result

    try:
        from scripts.import_normalized_benchmark import import_benchmark

        source_dir, dataset_id = _benchmark_source(request.run_id)
        result["activation"] = {
            "status": "ok",
            "dataset": dataset_id,
            "indexes": import_benchmark(
                source_dir,
                dataset_id=dataset_id,
                ner_concurrency=16,
                ner_retries=1,
            ),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Não foi possível ativar o corpus da execução: {exc}",
        ) from exc
    return result

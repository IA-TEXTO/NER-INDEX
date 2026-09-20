import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.evaluation_service import EvaluationDatasetError, load_evaluation_dataset


router = APIRouter(
    prefix="/experiments",
    tags=["Experiments"],
)


class DatasetImportRequest(BaseModel):
    rebuild_embeddings: bool = True


def _dataset_path() -> Path:
    return Path(
        os.getenv(
            "EXPERIMENT_DATASET_PATH",
            "experiments/datasets/legal_retrieval_benchmark.json",
        )
    )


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

"""NER providers normalized to the entity-index contract.

The index never depends on a vendor-specific response. Every provider returns
``{"entidades": {label: [{entidade, confianca, posicoes}]}}`` so a corpus can
be processed again with another model without changing its schema.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NERModel:
    id: str
    name: str
    description: str
    provider: str
    model_name: str | None = None
    source_url: str | None = None


MODELS: dict[str, NERModel] = {
    "bertimbau-lenerbr": NERModel(
        id="bertimbau-lenerbr",
        name="BERTimbau LeNER-Br (GPU)",
        description="Português jurídico brasileiro; pessoa, organização, local, tempo, legislação e jurisprudência.",
        provider="huggingface",
        model_name=settings.ner_model_name,
        source_url="https://huggingface.co/pierreguillou/ner-bert-base-cased-pt-lenerbr",
    ),
    "remote-api": NERModel(
        id="remote-api",
        name="API NER externa (legado)",
        description="Extrator HTTP configurado em NER_API_URL.",
        provider="http",
    ),
}

_pipeline: Any | None = None
_pipeline_key: tuple[str, str] | None = None
_pipeline_lock = threading.RLock()


def _merge_wordpiece_fragments(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Restore one entity when the token-classification pipeline splits a word.

    Some LeNER-Br outputs keep consecutive WordPieces as separate predictions
    despite ``aggregation_strategy="simple"`` (for example ``Ja``, ``##la``
    and ``##pão``).  Adjacent offsets with the same label cannot represent two
    whitespace-delimited entities, so joining them is deterministic and keeps
    the original text span as the source of truth.  We deliberately do not
    merge spans separated by whitespace: ``João Maria`` may be two people.
    """

    merged: list[dict[str, Any]] = []
    for prediction in predictions:
        start, end = prediction.get("start"), prediction.get("end")
        label = str(prediction.get("entity_group") or prediction.get("entity") or "ENTIDADE")
        if start is None or end is None:
            continue
        current = dict(prediction)
        current["start"], current["end"] = int(start), int(end)
        current["entity_group"] = label
        if (
            merged
            and merged[-1]["entity_group"] == label
            and merged[-1]["end"] == current["start"]
        ):
            # Confidence remains extraction provenance only. The conservative
            # minimum describes the reconstructed span without entering rank.
            merged[-1]["end"] = current["end"]
            merged[-1]["score"] = min(
                float(merged[-1].get("score") or 0.0),
                float(current.get("score") or 0.0),
            )
            merged[-1]["word"] = f'{merged[-1].get("word", "")}{current.get("word", "").removeprefix("##")}'
        else:
            merged.append(current)
    return merged


def available_models() -> list[dict[str, str | None]]:
    return [
        {"id": model.id, "name": model.name, "description": model.description,
         "provider": model.provider, "model_name": model.model_name, "source_url": model.source_url}
        for model in MODELS.values()
    ]


class NERClient:
    """Extract entities using either the local GPU model or the legacy API."""

    def __init__(self, provider: str | None = None):
        self.provider = provider or settings.ner_provider
        if self.provider not in MODELS:
            raise ValueError(f"NER desconhecido: {self.provider}")

    @property
    def model(self) -> NERModel:
        return MODELS[self.provider]

    async def extract_entities(self, text: str) -> dict[str, Any]:
        if not text.strip():
            return {"entidades": {}}
        if self.model.provider == "http":
            return await self._extract_remote(text)
        return await asyncio.to_thread(self._extract_huggingface, text)

    async def _extract_remote(self, text: str) -> dict[str, Any]:
        if not settings.ner_api_url:
            raise RuntimeError("NER_API_URL não foi configurada para o provedor remote-api.")
        url = f"{settings.ner_api_url.rstrip('/')}/api/ner/extrair"
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, data={"texto": text, "formato": "json"})
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _chunks(text: str, max_chars: int = 1200, overlap: int = 180):
        """Use overlapping word boundaries so BERT's 512-token limit is safe."""
        if len(text) <= max_chars:
            yield text, 0
            return
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + max_chars // 2, end)
                if boundary > start:
                    end = boundary
            yield text[start:end], start
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

    def _get_pipeline(self):
        global _pipeline, _pipeline_key
        model_name = self.model.model_name or settings.ner_model_name
        key = (model_name, settings.ner_device)
        with _pipeline_lock:
            if _pipeline is None or _pipeline_key != key:
                import torch
                from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

                requested_device = settings.ner_device.lower()
                if requested_device.startswith("cuda") and not torch.cuda.is_available():
                    raise RuntimeError(
                        "NER_DEVICE=cuda foi solicitado, mas o PyTorch não encontrou uma GPU NVIDIA. "
                        "Verifique Docker/NVIDIA Container Toolkit."
                    )
                device = 0 if requested_device.startswith("cuda") else -1
                logger.info("Carregando NER %s em %s", model_name, "GPU" if device >= 0 else "CPU")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                # Some BERTimbau checkpoints do not publish a finite token
                # limit in tokenizer_config.json. TokenClassificationPipeline
                # only enables its safe truncation/stride path when this value
                # is set, so pin the BERT architecture limit explicitly.
                if tokenizer.model_max_length > 100_000:
                    tokenizer.model_max_length = 512
                _pipeline = pipeline(
                    "token-classification",
                    model=AutoModelForTokenClassification.from_pretrained(model_name),
                    tokenizer=tokenizer,
                    aggregation_strategy="simple",
                    device=device,
                )
                _pipeline_key = key
        return _pipeline

    def _extract_huggingface(self, text: str) -> dict[str, Any]:
        extractor = self._get_pipeline()
        grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        seen_positions: set[tuple[str, int, int]] = set()
        for chunk, offset in self._chunks(text):
            # ``stride`` lets the pipeline cover a rare chunk whose OCR words
            # expand to more than 512 WordPieces, instead of silently losing
            # its suffix.
            # TokenClassificationPipeline reads the tokenizer maximum length
            # and enables truncation internally. Passing ``truncation`` or
            # ``max_length`` here is rejected by recent Transformers releases.
            # ``stride`` remains supported and preserves entities spanning a
            # token window boundary.
            predictions = _merge_wordpiece_fragments(list(extractor(chunk, stride=64)))
            for prediction in predictions:
                start, end = prediction.get("start"), prediction.get("end")
                if start is None or end is None:
                    continue
                start, end = int(start) + offset, int(end) + offset
                label = str(prediction.get("entity_group") or prediction.get("entity") or "ENTIDADE")
                label = label.removeprefix("B-").removeprefix("I-").upper()
                position_key = (label, start, end)
                if position_key in seen_positions:
                    continue
                seen_positions.add(position_key)
                value = text[start:end].strip() or str(prediction.get("word") or "").strip()
                if not value:
                    continue
                item = grouped[label].setdefault(
                    value.casefold(),
                    {"entidade": value, "confianca": float(prediction.get("score") or 0.0), "posicoes": []},
                )
                item["confianca"] = max(item["confianca"], float(prediction.get("score") or 0.0))
                item["posicoes"].append({"inicio": start, "fim": end})
        return {"entidades": {label: list(values.values()) for label, values in grouped.items()}}

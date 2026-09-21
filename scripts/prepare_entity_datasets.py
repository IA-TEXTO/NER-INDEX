#!/usr/bin/env python3
"""Prepare Quati and DBpedia-Entity entity-oriented retrieval subsets.

Only qrel documents for selected entity-bearing queries are materialized. This
keeps the experiment reproducible and makes it possible to create all indexes
for the same candidate pool before calculating metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings

QUATI_BASE = "https://huggingface.co/datasets/unicamp-dl/quati/resolve/main"
DBPEDIA_ZIP = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/dbpedia-entity.zip"


def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "BertIndex/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response, tmp.open("wb") as output:
        total = response.headers.get("Content-Length")
        total_int = int(total) if total else 0
        copied = 0
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if total_int and copied % (64 * 1024 * 1024) < len(chunk):
                print(f"Downloaded {copied / total_int:.0%}", flush=True)
    tmp.replace(path)


async def ner_query(text: str, client: httpx.AsyncClient, semaphore: asyncio.Semaphore):
    async with semaphore:
        try:
            response = await client.post(
                f"{settings.ner_api_url.rstrip('/')}/api/ner/extrair",
                data={"texto": text, "formato": "json"},
            )
            response.raise_for_status()
            payload = response.json()
            entities = []
            for entity_type, values in payload.get("entidades", {}).items():
                if str(entity_type).upper() in {
                    "PESSOA", "LOCAL", "PERSON", "LOCATION", "PER", "LOC"
                }:
                    entities.extend(
                        {
                            "type": str(entity_type),
                            "value": str(item.get("entidade") or ""),
                        }
                        for item in values or []
                        if item.get("entidade")
                    )
            return entities, None
        except Exception as exc:
            return [], f"{type(exc).__name__}: {exc}"


async def annotate_queries(queries: list[dict[str, str]]) -> tuple[dict[str, list[dict[str, str]]], list[str]]:
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=30.0),
        limits=limits,
    ) as client:
        semaphore = asyncio.Semaphore(16)
        values = await asyncio.gather(
            *(ner_query(row["text"], client, semaphore) for row in queries)
        )
    annotations = {}
    errors = []
    for row, (entities, error) in zip(queries, values):
        annotations[row["id"]] = entities
        if error:
            errors.append(f"{row['id']}: {error}")
    return annotations, errors


def load_quati_topics(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {
            row["query_id"].strip(): row["query"].strip()
            for row in csv.DictReader(handle, delimiter="\t")
        }


QUATI_ENTITY_HINTS = {
    "guiana", "suriname", "bolívia", "bolivia", "conmebol", "uruguaia",
    "uruguai", "johann sebastian bach", "nordeste brasileiro",
    "áfrica do sul", "africa do sul", "rio de janeiro", "portugal",
    "chapada diamantina", "volta redonda", "brasil", "brasileiro",
    "brasileiros",
}


def _quati_entity_hint(text: str) -> bool:
    lowered = text.casefold()
    if any(hint in lowered for hint in QUATI_ENTITY_HINTS):
        return True
    # Keep multi-token proper names even when the NER model missed them.
    tokens = re.findall(r"\b[A-ZÁÉÍÓÚÃÕÂÊÔÇ][\wÁÉÍÓÚÃÕÂÊÔÇ-]+\b", text)
    return len(tokens) >= 2


def load_quati_qrels(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 4:
                continue
            rows.append(
                {
                    "query_id": parts[0],
                    "doc_id": parts[2],
                    "score": parts[3],
                }
            )
    return rows


def prepare_quati(output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    topics_path = output / "quati_all_topics.tsv"
    qrels_path = output / "quati_1M_qrels.txt"
    corpus_path = output / "quati_1M.tsv"
    download(f"{QUATI_BASE}/topics/quati_all_topics.tsv?download=true", topics_path)
    download(f"{QUATI_BASE}/qrels/quati_1M_qrels.txt?download=true", qrels_path)
    download(f"{QUATI_BASE}/quati_1M.tsv?download=true", corpus_path)

    all_qrels = load_quati_qrels(qrels_path)
    qrel_query_ids = sorted({row["query_id"] for row in all_qrels})
    topics = load_quati_topics(topics_path)
    queries = [
        {"id": query_id, "text": topics[query_id]}
        for query_id in qrel_query_ids
        if query_id in topics
    ]
    annotations, errors = asyncio.run(annotate_queries(queries))
    selected_ids = {
        row["id"]
        for row in queries
        if annotations.get(row["id"]) or _quati_entity_hint(row["text"])
    }
    if not selected_ids:
        raise RuntimeError("O NER não identificou PESSOA/LOCAL em nenhuma consulta Quati.")
    selected_queries = [row for row in queries if row["id"] in selected_ids]
    selected_qrels = [row for row in all_qrels if row["query_id"] in selected_ids]
    doc_ids = {row["doc_id"] for row in selected_qrels}

    normalized = output / "corpus.jsonl"
    found = set()
    with corpus_path.open(encoding="utf-8") as source, normalized.open("w", encoding="utf-8") as target:
        for line in source:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2 or parts[0] not in doc_ids:
                continue
            found.add(parts[0])
            target.write(
                json.dumps({"_id": parts[0], "title": parts[0], "text": parts[1]}, ensure_ascii=False)
                + "\n"
            )
    missing = sorted(doc_ids - found)
    if missing:
        raise RuntimeError(f"Quati possui {len(missing)} documentos qrel ausentes no corpus.")

    _write_normalized(output, selected_queries, selected_qrels)
    manifest = {
        "dataset": "Quati",
        "source": QUATI_BASE,
        "source_corpus": "quati_1M.tsv",
        "selection": "consultas com PESSOA/LOCAL detectada pelo NER ou nome próprio explícito no texto; o critério foi registrado para evitar perda causada por falso negativo do NER de consulta",
        "queries_total_with_qrels": len(queries),
        "queries_selected": len(selected_queries),
        "qrels_selected": len(selected_qrels),
        "documents_selected": len(found),
        "query_entity_annotations": annotations,
        "ner_query_errors": errors,
    }
    (output / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _dbpedia_doc_id(value: str) -> str:
    return value.strip().strip("<>")


def load_dbpedia_qrels(path: Path, split: str) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 4:
                continue
            query_id, _, doc_id, score = parts
            rows.append(
                {
                    "query_id": query_id,
                    "doc_id": _dbpedia_doc_id(doc_id),
                    "score": score,
                }
            )
    # The GitHub qrels are complete. To keep a controlled run manageable, the
    # selector below chooses entity-oriented queries and their full judgments.
    return rows


def prepare_dbpedia(output: Path, split: str = "dev") -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "dbpedia-entity.zip"
    download(DBPEDIA_ZIP, archive)

    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        query_name = next(name for name in names if name.endswith("queries.jsonl"))
        qrel_name = next(
            name for name in names
            if name.endswith(f"qrels/{split}.tsv")
        )
        corpus_name = next(name for name in names if name.endswith("corpus.jsonl"))
        queries = []
        with bundle.open(query_name) as handle:
            for raw in handle:
                item = json.loads(raw)
                queries.append({"id": str(item["_id"]), "text": str(item["text"]).strip()})
        qrels = []
        with bundle.open(qrel_name) as handle:
            header = handle.readline()
            for raw in handle:
                parts = raw.decode("utf-8").strip().split("\t")
                if len(parts) >= 3:
                    qrels.append(
                        {
                            "query_id": parts[0],
                            "doc_id": _dbpedia_doc_id(parts[1]),
                            "score": parts[2],
                        }
                    )

        query_by_id = {row["id"]: row for row in queries}
        qrel_query_ids = {row["query_id"] for row in qrels}
        candidate_queries = [
            row for row in queries
            if row["id"] in qrel_query_ids
            and (
                row["id"].startswith("SemSearch_ES")
                or row["id"].startswith("QALD2")
                or re.search(r"\b(who|where|which city|which country|mayor|born)\b", row["text"], re.I)
            )
        ]
        annotations, errors = asyncio.run(annotate_queries(candidate_queries))
        selected_ids = {
            query_id
            for query_id, values in annotations.items()
            if values
        }
        # SemSearch_ES is explicitly the named-entity subset in DBpedia-Entity.
        # Include it even when the Portuguese NER misses an English name.
        selected_ids.update(
            row["id"] for row in candidate_queries
            if row["id"].startswith("SemSearch_ES")
        )
        selected_queries = [row for row in queries if row["id"] in selected_ids]
        selected_qrels = [row for row in qrels if row["query_id"] in selected_ids]
        doc_ids = {row["doc_id"] for row in selected_qrels}

        normalized = output / "corpus.jsonl"
        found = set()
        with bundle.open(corpus_name) as source, normalized.open("w", encoding="utf-8") as target:
            for raw in source:
                item = json.loads(raw)
                doc_id = _dbpedia_doc_id(str(item["_id"]))
                if doc_id not in doc_ids:
                    continue
                found.add(doc_id)
                target.write(
                    json.dumps(
                        {
                            "_id": doc_id,
                            "title": str(item.get("title") or doc_id),
                            "text": str(item.get("text") or ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    missing = sorted(doc_ids - found)
    if missing:
        raise RuntimeError(f"DBpedia possui {len(missing)} documentos qrel ausentes no corpus.")

    _write_normalized(output, selected_queries, selected_qrels)
    manifest = {
        "dataset": "DBpedia-Entity v2",
        "source": DBPEDIA_ZIP,
        "split": split,
        "selection": "SemSearch_ES/QALD2 e consultas com termos de pessoa/local identificadas pelo NER",
        "queries_total": len(queries),
        "queries_selected": len(selected_queries),
        "qrels_selected": len(selected_qrels),
        "documents_selected": len(found),
        "query_entity_annotations": annotations,
        "ner_query_errors": errors,
    }
    (output / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _write_normalized(
    output: Path,
    queries: list[dict[str, str]],
    qrels: list[dict[str, str]],
) -> None:
    with (output / "queries.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "TEXT"])
        writer.writeheader()
        writer.writerows({"ID": row["id"], "TEXT": row["text"]} for row in queries)
    with (output / "qrels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["QUERY_ID", "DOC_ID", "SCORE"])
        writer.writeheader()
        writer.writerows(
            {"QUERY_ID": row["query_id"], "DOC_ID": row["doc_id"], "SCORE": row["score"]}
            for row in qrels
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="dataset", required=True)
    quati = subparsers.add_parser("quati")
    quati.add_argument("--output", type=Path, required=True)
    dbpedia = subparsers.add_parser("dbpedia")
    dbpedia.add_argument("--output", type=Path, required=True)
    dbpedia.add_argument("--split", default="dev", choices=["dev", "test"])
    args = parser.parse_args()
    result = (
        prepare_quati(args.output)
        if args.dataset == "quati"
        else prepare_dbpedia(args.output, args.split)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""Convert Ulysses-RFCorpus relevance-feedback files to BertIndex format."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


RELEVANCE = {"i": 0, "pr": 1, "r": 2}

# Legislative proposals can contain very large quoted or HTML-derived fields.
csv.field_size_limit(sys.maxsize)


def _literal(value: str) -> list:
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Campo de feedback inválido: {value[:100]!r}") from exc
    if not isinstance(parsed, list):
        raise ValueError("O campo de feedback precisa conter uma lista.")
    return parsed


def prepare(source_dir: Path, output_dir: Path) -> dict[str, int | str]:
    bills_path = source_dir / "bills_dataset.csv"
    feedback_path = source_dir / "relevance_feedback_dataset.csv"
    if not bills_path.exists() or not feedback_path.exists():
        raise FileNotFoundError("São necessários bills_dataset.csv e relevance_feedback_dataset.csv.")

    output_dir.mkdir(parents=True, exist_ok=True)
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    queries: list[dict[str, str]] = []
    selected_document_ids: set[str] = set()
    with feedback_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            query_id = str(row["id"]).strip()
            query = str(row["query"]).strip()
            if not query_id or not query:
                continue
            queries.append({"ID": query_id, "TEXT": query})
            for item in _literal(row["user_feedback"]):
                document_id = str(item.get("id") or "").strip()
                score = RELEVANCE.get(str(item.get("class") or "").strip().lower())
                if document_id and score is not None:
                    qrels[query_id][document_id] = max(score, qrels[query_id].get(document_id, 0))
                    selected_document_ids.add(document_id)
            # The dataset describes extra_results as relevant documents supplied
            # by the specialist that were absent from the original retrieval.
            for document_id in _literal(row["extra_results"]):
                normalized_id = str(document_id).strip()
                if normalized_id:
                    qrels[query_id][normalized_id] = max(2, qrels[query_id].get(normalized_id, 0))
                    selected_document_ids.add(normalized_id)

    corpus_count = 0
    found_ids: set[str] = set()
    with bills_path.open(encoding="utf-8-sig", newline="") as source, (output_dir / "corpus.jsonl").open("w", encoding="utf-8") as target:
        for row in csv.DictReader(source):
            document_id = str(row.get("name") or "").strip()
            if document_id not in selected_document_ids:
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            target.write(json.dumps({"_id": document_id, "title": document_id, "text": text}, ensure_ascii=False) + "\n")
            found_ids.add(document_id)
            corpus_count += 1

    missing_ids = selected_document_ids - found_ids
    with (output_dir / "queries.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "TEXT"])
        writer.writeheader()
        writer.writerows(queries)
    qrel_count = 0
    with (output_dir / "qrels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["QUERY_ID", "DOC_ID", "SCORE"])
        writer.writeheader()
        for query_id, documents in qrels.items():
            for document_id, score in documents.items():
                if document_id in found_ids:
                    writer.writerow({"QUERY_ID": query_id, "DOC_ID": document_id, "SCORE": score})
                    qrel_count += 1

    manifest = {
        "dataset": "Ulysses-RFCorpus",
        "source_repository": "https://github.com/ulysses-camara/Ulysses-RFCorpus",
        "source_doi": "https://doi.org/10.1007/s10579-024-09767-3",
        "selection": "Todos os projetos citados em user_feedback ou extra_results; extra_results recebe relevância 2.",
        "queries": len(queries),
        "requested_documents": len(selected_document_ids),
        "corpus_documents": corpus_count,
        "missing_documents": len(missing_ids),
        "qrels": qrel_count,
        "relevance_mapping": {"i": 0, "pr": 1, "r": 2, "extra_results": 2},
    }
    (output_dir / "selection_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

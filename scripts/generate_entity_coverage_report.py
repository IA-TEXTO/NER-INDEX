#!/usr/bin/env python3
"""Render a Markdown report from a persisted NER entity-coverage run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    coverage = data["coverage"]
    types = data["per_entity_type"]
    selection = data.get("selection_manifest") or {}
    lines = [
        f"# Cobertura NER — {data['dataset']}",
        "",
        f"**Execução:** `{data['executed_at_utc']}`  ",
        "**Execução no Docker:** sim  ",
        "**Banco:** isolado do corpus ativo do BertIndex  ",
        "",
        "## Corpus e protocolo",
        "",
        f"- Projetos indexados: **{data['documents']:,}**.",
        f"- Consultas de relevance feedback: **{selection.get('queries', 0):,}**.",
        f"- Qrels preservados: **{selection.get('qrels', 0):,}**.",
        f"- Documentos solicitados pelos julgamentos, mas ausentes do arquivo original: **{selection.get('missing_documents', 0):,}**.",
        "- O texto usado foi o campo `text` das proposições, sem OCR, pois o corpus já fornece texto digital.",
        "- O NER foi executado novamente para todo o recorte e os resultados foram persistidos como `entities` e `entity_mentions`.",
        "",
        "## Cobertura de entidades",
        "",
        "| Indicador | Documentos | Cobertura |",
        "|---|---:|---:|",
        f"| Qualquer entidade | {coverage['documents_with_any_entity']:,} | {coverage['documents_with_any_entity_rate']:.2%} |",
        f"| PESSOA | {coverage['documents_with_person']:,} | {coverage['documents_with_person_rate']:.2%} |",
        f"| LOCAL | {coverage['documents_with_local']:,} | {coverage['documents_with_local_rate']:.2%} |",
        f"| PESSOA e LOCAL | {coverage['documents_with_person_and_local']:,} | {coverage['documents_with_person_and_local_rate']:.2%} |",
        "",
        "| Tipo | Entidades canônicas | Menções | Documentos com menção |",
        "|---|---:|---:|---:|",
    ]
    for label in ("PESSOA", "LOCAL"):
        item = types.get(label, {"entities": 0, "mentions": 0, "documents": 0})
        lines.append(f"| {label} | {item['entities']:,} | {item['mentions']:,} | {item['documents']:,} |")
    lines.extend([
        "",
        "## Interpretação",
        "",
        "O corpus possui ampla presença de menções classificadas como PESSOA e presença mensurável de LOCAL, portanto é adequado para testar recuperação baseada em entidades nesses dois tipos. Esta medição é cobertura do indexador NER: não substitui uma avaliação de precisão/recall de extração, pois o corpus não foi usado aqui como anotação ouro de spans de entidade.",
        "",
        "## Reprodução",
        "",
        "```bash",
        "docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_ulysses_rf_eval api python3 -m scripts.run_ner_entity_coverage \\",
        "  --source-dir /app/data/benchmarks/ulysses_rf \\",
        "  --output-dir /app/experiments/runs/2026-09-22/09-20-00/ulysses_rf_entity_coverage \\",
        "  --concurrency 16 --retries 2",
        "```",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

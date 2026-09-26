#!/usr/bin/env python3
"""Generate an auditable Markdown report from a Docker benchmark run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--display-run-dir", default=None)
    args = parser.parse_args()

    run = json.loads((args.run_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    sweep = json.loads((args.run_dir / "hybrid_weight_sweep.json").read_text(encoding="utf-8"))
    run_metadata = args.run_dir / "import_metadata.json"
    metadata = json.loads((run_metadata if run_metadata.exists() else args.source_dir / "import_metadata.json").read_text(encoding="utf-8"))
    selection = json.loads((args.source_dir / "selection_manifest.json").read_text(encoding="utf-8"))
    query_annotations = selection.get("query_entity_annotations", {})
    selected_query_rows = list(csv_rows(args.run_dir / "queries.csv"))
    selected_query_ids = {row.get("ID", "") for row in selected_query_rows}
    annotated_queries = sum(bool(query_annotations.get(query_id)) for query_id in selected_query_ids)

    qrels_rows = list(csv_rows(args.source_dir / "qrels.csv"))
    pool = set(str(value) for value in metadata.get("ner_document_ids", []))
    qrel_docs = {str(row["DOC_ID"]) for row in qrels_rows}
    qrels_in_pool = {doc_id for doc_id in qrel_docs if doc_id in pool}
    relevant_qrels = {str(row["DOC_ID"]) for row in qrels_rows if int(row["SCORE"]) >= 1}
    relevant_in_pool = relevant_qrels & pool

    dataset = metadata.get("dataset", selection.get("dataset", args.source_dir.name))
    display_run_dir = args.display_run_dir or str(args.run_dir)
    dataset_dir = "quati_entity" if "Quati" in dataset else "dbpedia_entity"
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Relatório de recuperação de informação — {dataset}",
        "",
        f"**Execução:** `{run.get('run_date')}`  ",
        f"**Pasta da execução:** `{display_run_dir}`  ",
        "**Execução no Docker:** sim  ",
        "",
        "## 1. Escopo e coerência do experimento",
        "",
        "O experimento usa documentos com o mesmo texto do corpus normalizado para os quatro métodos: NER, BM25, busca híbrida NER+BM25 e embeddings. O ranking é avaliado somente no pool comum de documentos que possui pelo menos uma menção NER persistida; BM25 e embeddings também foram reconstruídos sobre o corpus completo antes do filtro do pool. As métricas e seus denominadores de relevância usam apenas documentos julgados dentro desse pool; julgamentos externos são informados à parte e não penalizam o Recall de documentos que os métodos não podiam recuperar.",
        "",
        f"- Documentos importados: **{metadata.get('documents', 0)}**.",
        f"- Consultas: **{metadata.get('queries', 0)}**.",
        f"- Consultas avaliáveis com ao menos um relevante no pool comum: **{run.get('evaluation_queries_with_relevant_documents_in_pool', 0)}**.",
        f"- Linhas de qrels: **{metadata.get('qrels', 0)}**.",
        f"- Pool comum com NER: **{metadata.get('candidate_documents', 0)}** documentos.",
        f"- Documentos qrel no pool comum: **{len(qrels_in_pool)}** de **{len(qrel_docs)}**.",
        f"- Documentos relevantes (score ≥ 1) no pool: **{len(relevant_in_pool)}** de **{len(relevant_qrels)}**.",
        f"- Processamento NER: **{metadata.get('ner_documents_processed', 0)}/{metadata.get('documents', 0)}**, falhas: **{metadata.get('ner_documents_failed', 0)}**.",
        "",
        "A seleção de consultas foi definida antes da avaliação: " + str(selection.get("selection", "critério registrado no manifesto")) + ".",
        f"O manifesto registra consulta(s) com entidade PESSOA/LOCAL identificada pelo NER: **{annotated_queries}/{len(selected_query_ids)} consultas selecionadas**. As demais selecionadas pelo critério de nome próprio são uma limitação para a comparação do NER de consulta; os resultados medem recuperação/ranking no Quati, não qualidade de extração de entidades.",
        "",
        "## 2. Índices construídos",
        "",
        f"- NER: {metadata.get('ner_entities', 0)} entidades e {metadata.get('ner_mentions', 0)} menções persistidas.",
        "- Reconstrução de WordPieces do NER: " + ("ativada; fragmentos contíguos da mesma entidade foram unidos por offset." if metadata.get("ner_wordpiece_reconstruction") else "não registrada.") + "",
        f"- Limiar de agrupamento de entidades: `{metadata.get('ner_grouping_threshold', 90.0):.1f}`.",
        "- NER / EntityIndexScore: para cada entidade da consulta, seleciona a melhor entidade do documento com o mesmo label e calcula `similaridade × TF × IDF`; o score final é a soma dividida pela quantidade de entidades da consulta. A confiança retornada pelo modelo NER não participa do ranking.",
        "- IDF de entidade: `log(total_documentos / documentos_com_a_entidade)`; TF é o número de menções da entidade no documento. Para a fusão, o valor é mapeado por `EntityScore / (1 + EntityScore)`, sem forçar o melhor resultado a 1; o valor bruto permanece registrado como evidência.",
        f"- BM25: {metadata.get('bm25', {}).get('documents', 0)} documentos, vocabulário de {metadata.get('bm25', {}).get('vocabulary', 0)} termos, representação documento-termo `{metadata.get('bm25', {}).get('matrix_shape')}`.",
        f"- Embeddings: {metadata.get('embeddings', {}).get('documents', 0)} documentos, dimensão {metadata.get('embeddings', {}).get('dimension', 0)}, matriz `{metadata.get('embeddings', {}).get('matrix_shape')}`.",
        "- BM25 Okapi: `k1=1.5`, `b=0.75`, com unigramas e bigramas. O score lexical usado na fusão é normalizado pelo maior score BM25 daquela consulta; o score Okapi bruto também é preservado nos resultados.",
        "- Pré-processamento BM25: Unicode NFKD, remoção de acentos, lowercase, pontuação e stopwords em português; sem stemming ou lematização.",
        "- Embeddings não participam da fusão híbrida; são baseline semântico separado.",
        "",
        "## 3. Métricas",
        "",
        "Precision@K usa K como denominador; Recall@K usa documentos relevantes (SCORE ≥ 1) dentro do pool comum; F1@K é calculado a partir dessas medidas e nDCG@K preserva a graduação original dos julgamentos dentro do pool. Julgamentos fora do pool não entram no denominador. Consultas sem relevante dentro do pool são preservadas nos arquivos por consulta, mas não entram nas médias agregadas; portanto, os valores abaixo são médias macro das consultas avaliáveis.",
        "",
        "### Resultados dos métodos",
        "",
        "| Método | P@1 | P@3 | P@5 | P@10 | Recall@10 | F1@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("ner", "bm25", "hybrid", "embeddings"):
        values = run["metrics"][method]
        lines.append(
            f"| {method} | {pct(values['1']['precision_at_k'])} | {pct(values['3']['precision_at_k'])} | {pct(values['5']['precision_at_k'])} | {pct(values['10']['precision_at_k'])} | {pct(values['10']['recall_at_k'])} | {pct(values['10']['f1_at_k'])} | {pct(values['10']['ndcg_at_k'])} |"
        )

    lines.extend([
        "",
        "### Varredura dos pesos híbridos",
        "",
        "Cada linha usa `NER weight + BM25 weight = 1.0`. Embeddings não entram nessa combinação.",
        f"A média da varredura também usa apenas as {sweep.get('evaluation_queries_with_relevant_documents_in_pool', 0)} consultas avaliáveis no pool comum.",
        "",
        "| Peso NER | Peso BM25 | P@10 | Recall@10 | F1@10 | nDCG@10 |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for item in sweep["weights"]:
        values = item["metrics"]["10"]
        lines.append(f"| {item['ner_weight']:.1f} | {item['bm25_weight']:.1f} | {pct(values['precision_at_k'])} | {pct(values['recall_at_k'])} | {pct(values['f1_at_k'])} | {pct(values['ndcg_at_k'])} |")

    lines.extend(["", "### Melhores configurações", ""])
    for key in ("precision_at_k@10", "recall_at_k@10", "f1_at_k@10", "ndcg_at_k@10"):
        best = sweep["best"][key]
        lines.append(f"- **{key}:** NER={best['ner_weight']:.1f}, BM25={best['bm25_weight']:.1f}, valor={best['value']:.6f}.")

    lines.extend([
        "",
        "## 4. Interpretação",
        "",
        "A busca híbrida soma scores normalizados dos dois índices e mantém a evidência de cada componente. O ponto 0,5/0,5 é o baseline comparável; a tabela de varredura mostra se outros pesos melhoram a métrica. A melhor configuração deve ser escolhida por métrica e conjunto de consultas, sem tratá-la como parâmetro universal.",
        "",
        "Resultados positivos de P@K significam que documentos julgados relevantes apareceram no topo do ranking. Eles não medem, por si só, se cada entidade NER foi extraída corretamente. A avaliação de qualidade de extração NER exigiria anotações de entidades no texto e métricas próprias de NER, como precisão, recall e F1 de span.",
        "",
        "## 5. Limitações registradas",
        "",
        "- O NER disponível é orientado a português; no DBpedia, as consultas e os textos são majoritariamente em inglês. Isso limita a cobertura do NER e deve ser considerado ao comparar os métodos.",
        "- O pool comum com menção NER reduz a cobertura artificialmente e pode introduzir viés de seleção. Portanto, estes números são um experimento controlado de comparabilidade, não uma avaliação full-corpus.",
        "- O DBpedia usa a divisão `dev` do pacote BEIR; o Quati usa o subconjunto de consultas de entidade definido no manifesto. Os resultados não devem ser comparados como se fossem o mesmo benchmark.",
        "- O score 0,5/0,5 da execução principal e a varredura de 0,0 a 1,0 estão salvos nos JSON/CSV da pasta da execução.",
        "",
        "## 6. Reprodução no Docker",
        "",
        "```bash",
        "# Use um banco isolado para não substituir os documentos da aplicação.",
        "docker compose exec postgres sh -c 'createdb -U \"$POSTGRES_USER\" bertindex_bm25_eval'",
        "# No comando Python, importe app.db.models antes de criar as tabelas.",
        f"docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/{display_run_dir}/index/bm25 -e EMBEDDING_INDEX_DIR=/app/{display_run_dir}/index/embeddings api python3 -c 'import app.db.models; from app.db.database import Base,engine; Base.metadata.create_all(bind=engine)'",
        f"docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/{display_run_dir}/index/bm25 -e EMBEDDING_INDEX_DIR=/app/{display_run_dir}/index/embeddings api python3 -m scripts.import_normalized_benchmark --source-dir /app/data/benchmarks/{dataset_dir} --dataset-id {dataset} --ner-concurrency 16 --ner-retries 1",
        f"docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/{display_run_dir}/index/bm25 -e EMBEDDING_INDEX_DIR=/app/{display_run_dir}/index/embeddings api python3 -m scripts.run_juristcu_benchmark --source-dir /app/data/benchmarks/{dataset_dir} --output-dir /app/{display_run_dir} --top-k 10",
        f"docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/{display_run_dir}/index/bm25 -e EMBEDDING_INDEX_DIR=/app/{display_run_dir}/index/embeddings api python3 -m scripts.run_hybrid_weight_sweep --source-dir /app/data/benchmarks/{dataset_dir} --output-dir /app/{display_run_dir} --top-k 10 --step 0.1",
        "```",
        "",
        "## 7. Arquivos da execução",
        "",
        "- `benchmark_results.json`: resultados completos por consulta e método.",
        "- `summary.csv`: tabela agregada dos métodos.",
        "- `per_query.csv`: métricas por consulta.",
        "- `hybrid_weight_sweep.json`: todas as combinações de pesos e melhores pontos.",
        "- `hybrid_weight_sweep.csv`: varredura em formato tabular.",
        "- `queries.csv`, `qrels.csv` e `selection_manifest.json`: consultas, julgamentos e regra de seleção usados no replay.",
        "- `import_metadata.json` e `index/`: configuração, assinatura do corpus e artefatos persistidos de BM25/embeddings.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def csv_rows(path: Path):
    import csv
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


if __name__ == "__main__":
    main()

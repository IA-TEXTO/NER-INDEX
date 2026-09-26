# Relatório de recuperação de informação — Quati-entity-queries-BM25

**Nome:** Execução — Quati-entity-queries-BM25-1.0-similaridade  
**Execução:** `2026-09-25T14:18:57.213508-03:00` (America/Sao_Paulo)  
**Pasta da execução:** `experiments/runs/2026-09-25/14-18-57/execucao-quati-entity-queries-bm25-1-0-similaridade`  
**Corpus:** `quati_bm25`

## Configuração reprodutível

- Top-K: **10**.
- Métodos: **ner, bm25, hybrid, embeddings**.
- Threshold de similaridade NER: **100.00**.
- Similaridade de agrupamento na indexação NER: **100.00%**.
- Peso NER/BM25: **0.20 / 0.80**.
- Consultas: **27**; julgamentos: **1006**.

## Métricas agregadas

| Método | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| NER | 0.0778 | 0.0698 | 0.0692 | 0.1249 |
| BM25 | 0.3481 | 0.2420 | 0.2562 | 0.3931 |
| HYBRID | 0.3630 | 0.2502 | 0.2671 | 0.4116 |
| EMBEDDINGS | 0.3000 | 0.1798 | 0.2086 | 0.3606 |

## Varredura de pesos híbridos

Nenhuma varredura de pesos foi executada nesta execução.

## Evidências arquivadas

- `benchmark_results.json`: parâmetros, métricas, resultados e métricas por consulta.
- `config.json`: configuração reproduzível da interface.
- `summary.csv`, `per_query.csv`, `results.csv`, `queries.csv` e `qrels.csv`: dados tabulares para auditoria e exportação.
- `hybrid_weight_sweep.json`: resultados da varredura de pesos, quando executada.

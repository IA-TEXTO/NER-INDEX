# Relatório de recuperação de informação — Quati-entity-queries-BM25

**Nome:** Execução — Quati-entity-queries-BM25  
**Execução:** `2026-09-25T14:31:30.534906-03:00` (America/Sao_Paulo)  
**Pasta da execução:** `experiments/runs/2026-09-25/14-31-30/execucao-quati-entity-queries-bm25`  
**Corpus:** `quati_bm25`

## Configuração reprodutível

- Top-K: **10**.
- Métodos: **ner, bm25, hybrid, embeddings**.
- Threshold de similaridade NER: **98.00**.
- Similaridade de agrupamento na indexação NER: **98.00%**.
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

| Peso NER | Peso BM25 | P@K | Recall@K | F1@K | nDCG@K |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 0.3481 | 0.2420 | 0.2562 | 0.3931 |
| 0.10 | 0.90 | 0.3519 | 0.2444 | 0.2593 | 0.4003 |
| 0.20 | 0.80 | 0.3630 | 0.2502 | 0.2671 | 0.4116 |
| 0.30 | 0.70 | 0.3519 | 0.2458 | 0.2608 | 0.4122 |
| 0.40 | 0.60 | 0.3407 | 0.2361 | 0.2515 | 0.4024 |
| 0.50 | 0.50 | 0.3370 | 0.2342 | 0.2489 | 0.4012 |
| 0.60 | 0.40 | 0.3148 | 0.2179 | 0.2313 | 0.3836 |
| 0.70 | 0.30 | 0.3000 | 0.2102 | 0.2212 | 0.3598 |
| 0.80 | 0.20 | 0.2778 | 0.1978 | 0.2055 | 0.3394 |
| 0.90 | 0.10 | 0.2704 | 0.1946 | 0.2012 | 0.3280 |
| 1.00 | 0.00 | 0.1148 | 0.0982 | 0.1004 | 0.1531 |

## Evidências arquivadas

- `benchmark_results.json`: parâmetros, métricas, resultados e métricas por consulta.
- `config.json`: configuração reproduzível da interface.
- `summary.csv`, `per_query.csv`, `results.csv`, `queries.csv` e `qrels.csv`: dados tabulares para auditoria e exportação.
- `hybrid_weight_sweep.json`: resultados da varredura de pesos, quando executada.

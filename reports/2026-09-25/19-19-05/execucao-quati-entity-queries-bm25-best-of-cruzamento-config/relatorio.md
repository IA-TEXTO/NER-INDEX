# Relatório de recuperação de informação — Quati-entity-queries-BM25

**Nome:** Execução — Quati-entity-queries-BM25-best-of-cruzamento-config  
**Execução:** `2026-09-25T19:19:05.312586-03:00` (America/Sao_Paulo)  
**Pasta da execução:** `experiments/runs/2026-09-25/19-19-05/execucao-quati-entity-queries-bm25-best-of-cruzamento-config`  
**Corpus:** `quati_bm25`

## Configuração reprodutível

- Top-K: **10**.
- Métodos: **ner, bm25, hybrid, embeddings**.
- Threshold de similaridade NER: **70.00**.
- Similaridade de agrupamento na indexação NER: **60.00%**.
- Peso NER/BM25: **0.40 / 0.60**.
- Consultas: **27**; julgamentos: **1006**.

## Métricas agregadas

| Método | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| NER | 0.0885 | 0.0899 | 0.0833 | 0.1127 |
| BM25 | 0.3615 | 0.2513 | 0.2661 | 0.4082 |
| HYBRID | 0.3538 | 0.2507 | 0.2642 | 0.4141 |
| EMBEDDINGS | 0.3115 | 0.1867 | 0.2166 | 0.3744 |

## Varredura de pesos híbridos

| Peso NER | Peso BM25 | P@K | Recall@K | F1@K | nDCG@K |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 0.4462 | 0.3049 | 0.3246 | 0.4935 |
| 0.10 | 0.90 | 0.4538 | 0.2999 | 0.3259 | 0.5002 |
| 0.20 | 0.80 | 0.4615 | 0.3054 | 0.3319 | 0.5138 |
| 0.30 | 0.70 | 0.4769 | 0.3255 | 0.3481 | 0.5252 |
| 0.40 | 0.60 | 0.4769 | 0.3257 | 0.3483 | 0.5310 |
| 0.50 | 0.50 | 0.4577 | 0.3126 | 0.3343 | 0.5163 |
| 0.60 | 0.40 | 0.4423 | 0.3018 | 0.3216 | 0.5064 |
| 0.70 | 0.30 | 0.4077 | 0.2847 | 0.2992 | 0.4737 |
| 0.80 | 0.20 | 0.3846 | 0.2709 | 0.2828 | 0.4424 |
| 0.90 | 0.10 | 0.3423 | 0.2388 | 0.2505 | 0.3942 |
| 1.00 | 0.00 | 0.1269 | 0.1135 | 0.1115 | 0.1420 |

## Evidências arquivadas

- `benchmark_results.json`: parâmetros, métricas, resultados e métricas por consulta.
- `config.json`: configuração reproduzível da interface.
- `summary.csv`, `per_query.csv`, `results.csv`, `queries.csv` e `qrels.csv`: dados tabulares para auditoria e exportação.
- `hybrid_weight_sweep.json`: resultados da varredura de pesos, quando executada.

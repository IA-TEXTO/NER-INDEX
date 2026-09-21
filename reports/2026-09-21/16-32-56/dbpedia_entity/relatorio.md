# Relatório de recuperação de informação — DBpedia-Entity-v2-dev

**Execução:** `2026-09-21`  
**Pasta da execução:** `experiments/runs/2026-09-21/16-32-56/dbpedia_entity`  
**Execução no Docker:** sim  

## 1. Escopo e coerência do experimento

O experimento usa documentos com o mesmo texto do corpus normalizado para os quatro métodos: NER, TF-IDF, busca híbrida NER+TF-IDF e embeddings. O ranking é avaliado somente no pool comum de documentos que possui pelo menos uma menção NER persistida; TF-IDF e embeddings também foram reconstruídos sobre o corpus completo antes do filtro do pool. Assim, a comparação evita que um método receba documentos que outro não poderia indexar.

- Documentos importados: **1842**.
- Consultas: **28**.
- Linhas de qrels: **1843**.
- Pool comum com NER: **598** documentos.
- Documentos qrel no pool comum: **598** de **1842**.
- Documentos relevantes (score ≥ 1) no pool: **183** de **535**.
- Processamento NER: **1842/1842**, falhas: **0**.

A seleção de consultas foi definida antes da avaliação: SemSearch_ES/QALD2 e consultas com termos de pessoa/local identificadas pelo NER.

## 2. Índices construídos

- NER: 922 entidades e 1057 menções persistidas.
- TF-IDF: 1842 documentos, vocabulário de 67609 termos, matriz `[1842, 67609]`.
- Embeddings: 1842 documentos, dimensão 384, matriz `[1842, 384]`.
- N-gramas TF-IDF: unigramas e bigramas (`ngram_range=(1, 2)`).
- Embeddings não participam da fusão híbrida; são baseline semântico separado.

## 3. Métricas

Precision@K usa K como denominador; Recall@K e F1@K usam os documentos relevantes do qrels; nDCG@K preserva a graduação original dos julgamentos quando disponível. Os valores abaixo são médias sobre as consultas selecionadas.

### Resultados dos métodos

| Método | P@1 | P@3 | P@5 | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ner | 0.2857 | 0.2619 | 0.2071 | 0.1500 | 0.0722 | 0.0838 | 0.1240 |
| tfidf | 0.3214 | 0.3690 | 0.3643 | 0.3286 | 0.2025 | 0.2032 | 0.2271 |
| hybrid | 0.4286 | 0.4048 | 0.3714 | 0.3643 | 0.2139 | 0.2203 | 0.2533 |
| embeddings | 0.4643 | 0.3571 | 0.3429 | 0.2714 | 0.1349 | 0.1479 | 0.2434 |

### Varredura dos pesos híbridos

Cada linha usa `NER weight + TF-IDF weight = 1.0`. Embeddings não entram nessa combinação.

| Peso NER | Peso TF-IDF | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 0.3286 | 0.2025 | 0.2032 | 0.2271 |
| 0.1 | 0.9 | 0.3286 | 0.2025 | 0.2032 | 0.2364 |
| 0.2 | 0.8 | 0.3429 | 0.2075 | 0.2105 | 0.2444 |
| 0.3 | 0.7 | 0.3643 | 0.2139 | 0.2203 | 0.2531 |
| 0.4 | 0.6 | 0.3643 | 0.2139 | 0.2203 | 0.2533 |
| 0.5 | 0.5 | 0.3643 | 0.2139 | 0.2203 | 0.2533 |
| 0.6 | 0.4 | 0.3643 | 0.2139 | 0.2203 | 0.2533 |
| 0.7 | 0.3 | 0.3643 | 0.2139 | 0.2203 | 0.2533 |
| 0.8 | 0.2 | 0.3643 | 0.2139 | 0.2203 | 0.2529 |
| 0.9 | 0.1 | 0.3643 | 0.2139 | 0.2203 | 0.2529 |
| 1.0 | 0.0 | 0.3643 | 0.2139 | 0.2203 | 0.2527 |

### Melhores configurações

- **precision_at_k@10:** NER=0.3, TF-IDF=0.7, valor=0.364286.
- **recall_at_k@10:** NER=0.3, TF-IDF=0.7, valor=0.213903.
- **f1_at_k@10:** NER=0.3, TF-IDF=0.7, valor=0.220319.
- **ndcg_at_k@10:** NER=0.4, TF-IDF=0.6, valor=0.253336.

## 4. Interpretação

A busca híbrida soma scores normalizados dos dois índices e mantém a evidência de cada componente. O ponto 0,5/0,5 é o baseline comparável; a tabela de varredura mostra se outros pesos melhoram a métrica. A melhor configuração deve ser escolhida por métrica e conjunto de consultas, sem tratá-la como parâmetro universal.

Resultados positivos de P@K significam que documentos julgados relevantes apareceram no topo do ranking. Eles não medem, por si só, se cada entidade NER foi extraída corretamente. A avaliação de qualidade de extração NER exigiria anotações de entidades no texto e métricas próprias de NER, como precisão, recall e F1 de span.

## 5. Limitações registradas

- O NER disponível é orientado a português; no DBpedia, as consultas e os textos são majoritariamente em inglês. Isso limita a cobertura do NER e deve ser considerado ao comparar os métodos.
- O pool comum com menção NER reduz a cobertura artificialmente e pode introduzir viés de seleção. Portanto, estes números são um experimento controlado de comparabilidade, não uma avaliação full-corpus.
- O DBpedia usa a divisão `dev` do pacote BEIR; o Quati usa o subconjunto de consultas de entidade definido no manifesto. Os resultados não devem ser comparados como se fossem o mesmo benchmark.
- O score 0,5/0,5 da execução principal e a varredura de 0,0 a 1,0 estão salvos nos JSON/CSV da pasta da execução.

## 6. Reprodução no Docker

```bash
docker compose run --rm api python3 -m scripts.import_normalized_benchmark --source-dir /app/data/benchmarks/dbpedia_entity --dataset-id DBpedia-Entity-v2-dev --ner-concurrency 16 --ner-retries 1
docker compose run --rm -v $PWD/experiments/runs/2026-09-21/16-32-56/dbpedia_entity:/app/output api python3 -m scripts.run_juristcu_benchmark --source-dir /app/data/benchmarks/dbpedia_entity --output-dir /app/output --top-k 10
docker compose run --rm -v $PWD/experiments/runs/2026-09-21/16-32-56/dbpedia_entity:/app/output api python3 -m scripts.run_hybrid_weight_sweep --source-dir /app/data/benchmarks/dbpedia_entity --output-dir /app/output --top-k 10 --step 0.1
```

## 7. Arquivos da execução

- `benchmark_results.json`: resultados completos por consulta e método.
- `summary.csv`: tabela agregada dos métodos.
- `per_query.csv`: métricas por consulta.
- `hybrid_weight_sweep.json`: todas as combinações de pesos e melhores pontos.
- `hybrid_weight_sweep.csv`: varredura em formato tabular.

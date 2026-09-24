# Relatório de recuperação de informação — Quati-entity-queries-BM25

**Execução:** `2026-09-22`
**Pasta da execução:** `experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated`
**Execução no Docker:** sim

## 1. Escopo e coerência do experimento

O experimento usa documentos com o mesmo texto do corpus normalizado para os quatro métodos: NER, BM25, busca híbrida NER+BM25 e embeddings. O ranking é avaliado somente no pool comum de documentos que possui pelo menos uma menção NER persistida; BM25 e embeddings também foram reconstruídos sobre o corpus completo antes do filtro do pool. As métricas e seus denominadores de relevância usam apenas documentos julgados dentro desse pool; julgamentos externos são informados à parte e não penalizam o Recall de documentos que os métodos não podiam recuperar.

- Documentos importados: **997**.
- Consultas: **27**.
- Consultas avaliáveis com ao menos um relevante no pool comum: **24**.
- Linhas de qrels: **1006**.
- Pool comum com NER: **470** documentos.
- Documentos qrel no pool comum: **470** de **997**.
- Documentos relevantes (score ≥ 1) no pool: **203** de **419**.
- Processamento NER: **997/997**, falhas: **0**.

A seleção de consultas foi definida antes da avaliação: consultas com PESSOA/LOCAL detectada pelo NER ou nome próprio explícito no texto; o critério foi registrado para evitar perda causada por falso negativo do NER de consulta.
O manifesto registra consulta(s) com entidade PESSOA/LOCAL identificada pelo NER: **1/27 consultas selecionadas**. As demais selecionadas pelo critério de nome próprio são uma limitação para a comparação do NER de consulta; os resultados medem recuperação/ranking no Quati, não qualidade de extração de entidades.

## 2. Índices construídos

- NER: 1267 entidades e 1570 menções persistidas.
- NER / EntityIndexScore: para cada entidade da consulta, seleciona a melhor entidade do documento com o mesmo label e calcula `similaridade × TF × IDF`; o score final é a soma dividida pela quantidade de entidades da consulta. A confiança retornada pelo modelo NER não participa do ranking.
- IDF de entidade: `log(total_documentos / documentos_com_a_entidade)`; TF é o número de menções da entidade no documento. Para a fusão, o valor é mapeado de forma monotônica por `EntityScore / (1 + EntityScore)`, sem forçar o melhor resultado a 1, e o valor bruto continua registrado como evidência.
- BM25: 997 documentos, vocabulário de 111185 termos, representação documento-termo `[997, 111185]`.
- Embeddings: 997 documentos, dimensão 384, matriz `[997, 384]`.
- BM25 Okapi: `k1=1.5`, `b=0.75`, com unigramas e bigramas. O score lexical usado na fusão é normalizado pelo maior score BM25 daquela consulta; o score Okapi bruto também é preservado nos resultados.
- Pré-processamento BM25: Unicode NFKD, remoção de acentos, lowercase, pontuação e stopwords em português; sem stemming ou lematização.
- Embeddings não participam da fusão híbrida; são baseline semântico separado.

## 3. Métricas

Precision@K usa K como denominador; Recall@K usa documentos relevantes (SCORE ≥ 1) dentro do pool comum; F1@K é calculado a partir dessas medidas e nDCG@K preserva a graduação original dos julgamentos dentro do pool. Julgamentos fora do pool não entram no denominador. Consultas sem relevante dentro do pool são preservadas nos arquivos por consulta, mas não entram nas médias agregadas; portanto, os valores abaixo são médias macro das consultas avaliáveis.

### Resultados dos métodos

| Método | P@1 | P@3 | P@5 | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ner | 0.0000 | 0.0000 | 0.0083 | 0.0083 | 0.0139 | 0.0104 | 0.0085 |
| bm25 | 0.4583 | 0.5000 | 0.4333 | 0.3917 | 0.6288 | 0.4267 | 0.4762 |
| hybrid | 0.4583 | 0.5000 | 0.4333 | 0.3875 | 0.6218 | 0.4215 | 0.4758 |
| embeddings | 0.5833 | 0.5139 | 0.4417 | 0.3375 | 0.5099 | 0.3515 | 0.4862 |

### Varredura dos pesos híbridos

Cada linha usa `NER weight + BM25 weight = 1.0`. Embeddings não entram nessa combinação.
A média da varredura também usa apenas as 24 consultas avaliáveis no pool comum.

| Peso NER | Peso BM25 | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 0.3917 | 0.6288 | 0.4267 | 0.4762 |
| 0.1 | 0.9 | 0.3875 | 0.6218 | 0.4215 | 0.4768 |
| 0.2 | 0.8 | 0.3875 | 0.6218 | 0.4215 | 0.4768 |
| 0.3 | 0.7 | 0.3875 | 0.6218 | 0.4215 | 0.4776 |
| 0.4 | 0.6 | 0.3875 | 0.6218 | 0.4215 | 0.4762 |
| 0.5 | 0.5 | 0.3875 | 0.6218 | 0.4215 | 0.4758 |
| 0.6 | 0.4 | 0.3875 | 0.6218 | 0.4215 | 0.4758 |
| 0.7 | 0.3 | 0.3875 | 0.6218 | 0.4215 | 0.4749 |
| 0.8 | 0.2 | 0.3875 | 0.6218 | 0.4215 | 0.4749 |
| 0.9 | 0.1 | 0.3875 | 0.6218 | 0.4215 | 0.4749 |
| 1.0 | 0.0 | 0.0083 | 0.0139 | 0.0104 | 0.0085 |

### Melhores configurações

- **precision_at_k@10:** NER=0.0, BM25=1.0, valor=0.391667.
- **recall_at_k@10:** NER=0.0, BM25=1.0, valor=0.628791.
- **f1_at_k@10:** NER=0.0, BM25=1.0, valor=0.426709.
- **ndcg_at_k@10:** NER=0.3, BM25=0.7, valor=0.477565.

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
# Use um banco isolado para não substituir os documentos da aplicação.
docker compose exec postgres sh -c 'createdb -U "$POSTGRES_USER" bertindex_bm25_eval'
# No comando Python, importe app.db.models antes de criar as tabelas.
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/embeddings api python3 -c 'import app.db.models; from app.db.database import Base,engine; Base.metadata.create_all(bind=engine)'
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/embeddings api python3 -m scripts.import_normalized_benchmark --source-dir /app/data/benchmarks/quati_entity --dataset-id Quati-entity-queries-BM25 --ner-concurrency 16 --ner-retries 1
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/embeddings api python3 -m scripts.run_juristcu_benchmark --source-dir /app/data/benchmarks/quati_entity --output-dir /app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated --top-k 10
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated/index/embeddings api python3 -m scripts.run_hybrid_weight_sweep --source-dir /app/data/benchmarks/quati_entity --output-dir /app/experiments/runs/2026-09-22/09-07-30/quati_entity_score_saturated --top-k 10 --step 0.1
```

## 7. Arquivos da execução

- `benchmark_results.json`: resultados completos por consulta e método.
- `summary.csv`: tabela agregada dos métodos.
- `per_query.csv`: métricas por consulta.
- `hybrid_weight_sweep.json`: todas as combinações de pesos e melhores pontos.
- `hybrid_weight_sweep.csv`: varredura em formato tabular.
- `queries.csv`, `qrels.csv` e `selection_manifest.json`: consultas, julgamentos e regra de seleção usados no replay.
- `import_metadata.json` e `index/`: configuração, assinatura do corpus e artefatos persistidos de BM25/embeddings.

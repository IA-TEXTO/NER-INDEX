# Relatório de recuperação de informação — Quati-entity-queries-BM25

**Execução:** `2026-09-25`  
**Pasta da execução:** `experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85`  
**Execução no Docker:** sim  

## 1. Escopo e coerência do experimento

O experimento usa documentos com o mesmo texto do corpus normalizado para os quatro métodos: NER, BM25, busca híbrida NER+BM25 e embeddings. O ranking é avaliado somente no pool comum de documentos que possui pelo menos uma menção NER persistida; BM25 e embeddings também foram reconstruídos sobre o corpus completo antes do filtro do pool. As métricas e seus denominadores de relevância usam apenas documentos julgados dentro desse pool; julgamentos externos são informados à parte e não penalizam o Recall de documentos que os métodos não podiam recuperar.

- Documentos importados: **997**.
- Consultas: **27**.
- Consultas avaliáveis com ao menos um relevante no pool comum: **26**.
- Linhas de qrels: **1006**.
- Pool comum com NER: **958** documentos.
- Documentos qrel no pool comum: **958** de **997**.
- Documentos relevantes (score ≥ 1) no pool: **406** de **419**.
- Processamento NER: **997/997**, falhas: **0**.

A seleção de consultas foi definida antes da avaliação: consultas com PESSOA/LOCAL detectada pelo NER ou nome próprio explícito no texto; o critério foi registrado para evitar perda causada por falso negativo do NER de consulta.
O manifesto registra consulta(s) com entidade PESSOA/LOCAL identificada pelo NER: **1/27 consultas selecionadas**. As demais selecionadas pelo critério de nome próprio são uma limitação para a comparação do NER de consulta; os resultados medem recuperação/ranking no Quati, não qualidade de extração de entidades.

## 2. Índices construídos

- NER: 5957 entidades e 14258 menções persistidas.
- Reconstrução de WordPieces do NER: ativada; fragmentos contíguos da mesma entidade foram unidos por offset.
- Limiar de agrupamento de entidades: `85.0`.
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
| ner | 0.3077 | 0.2051 | 0.1615 | 0.1500 | 0.1677 | 0.1358 | 0.1707 |
| bm25 | 0.4615 | 0.5385 | 0.5154 | 0.4538 | 0.3580 | 0.3426 | 0.3993 |
| hybrid | 0.5000 | 0.5513 | 0.5231 | 0.4577 | 0.3540 | 0.3441 | 0.3981 |
| embeddings | 0.4231 | 0.4744 | 0.4692 | 0.4423 | 0.2652 | 0.3133 | 0.3504 |

### Varredura dos pesos híbridos

Cada linha usa `NER weight + BM25 weight = 1.0`. Embeddings não entram nessa combinação.
A média da varredura também usa apenas as 26 consultas avaliáveis no pool comum.

| Peso NER | Peso BM25 | P@10 | Recall@10 | F1@10 | nDCG@10 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 0.4538 | 0.3580 | 0.3426 | 0.3993 |
| 0.1 | 0.9 | 0.4654 | 0.3625 | 0.3493 | 0.4106 |
| 0.2 | 0.8 | 0.4731 | 0.3684 | 0.3556 | 0.4100 |
| 0.3 | 0.7 | 0.4808 | 0.3667 | 0.3593 | 0.4081 |
| 0.4 | 0.6 | 0.4731 | 0.3617 | 0.3543 | 0.4100 |
| 0.5 | 0.5 | 0.4577 | 0.3540 | 0.3441 | 0.3981 |
| 0.6 | 0.4 | 0.4385 | 0.3459 | 0.3328 | 0.3845 |
| 0.7 | 0.3 | 0.4154 | 0.3329 | 0.3165 | 0.3653 |
| 0.8 | 0.2 | 0.3808 | 0.3149 | 0.2941 | 0.3493 |
| 0.9 | 0.1 | 0.3577 | 0.2952 | 0.2739 | 0.3194 |
| 1.0 | 0.0 | 0.1500 | 0.1677 | 0.1358 | 0.1707 |

### Melhores configurações

- **precision_at_k@10:** NER=0.3, BM25=0.7, valor=0.480769.
- **recall_at_k@10:** NER=0.2, BM25=0.8, valor=0.368403.
- **f1_at_k@10:** NER=0.3, BM25=0.7, valor=0.359272.
- **ndcg_at_k@10:** NER=0.1, BM25=0.9, valor=0.410611.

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
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/embeddings api python3 -c 'import app.db.models; from app.db.database import Base,engine; Base.metadata.create_all(bind=engine)'
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/embeddings api python3 -m scripts.import_normalized_benchmark --source-dir /app/data/benchmarks/quati_entity --dataset-id Quati-entity-queries-BM25 --ner-concurrency 16 --ner-retries 1
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/embeddings api python3 -m scripts.run_juristcu_benchmark --source-dir /app/data/benchmarks/quati_entity --output-dir /app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85 --top-k 10
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_bm25_eval -e BM25_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/bm25 -e EMBEDDING_INDEX_DIR=/app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85/index/embeddings api python3 -m scripts.run_hybrid_weight_sweep --source-dir /app/data/benchmarks/quati_entity --output-dir /app/experiments/runs/2026-09-25/14-03-00/quati_wordpiece_grouping_85 --top-k 10 --step 0.1
```

## 7. Arquivos da execução

- `benchmark_results.json`: resultados completos por consulta e método.
- `summary.csv`: tabela agregada dos métodos.
- `per_query.csv`: métricas por consulta.
- `hybrid_weight_sweep.json`: todas as combinações de pesos e melhores pontos.
- `hybrid_weight_sweep.csv`: varredura em formato tabular.
- `queries.csv`, `qrels.csv` e `selection_manifest.json`: consultas, julgamentos e regra de seleção usados no replay.
- `import_metadata.json` e `index/`: configuração, assinatura do corpus e artefatos persistidos de BM25/embeddings.

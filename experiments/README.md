# Arquivo de experimentos

Os datasets e execuções do BertIndex ficam separados por finalidade e data.

```text
experiments/
├── datasets/
└── runs/
    └── AAAA-MM-DD/
        └── HH-MM-SS/
            └── dataset/
                ├── benchmark_results.json
                ├── hybrid_weight_sweep.json
                ├── hybrid_weight_sweep.csv
                ├── queries.csv
                └── qrels.csv
```

Cada execução recebe uma pasta de data e horário. Os benchmarks de entidade
usados neste estágio são Quati e DBpedia-Entity v2. O corpus selecionado é
carregado em um banco PostgreSQL isolado da execução, os três índices são reconstruídos e entram nos
rankings somente documentos do pool comum com NER, BM25 e embeddings
disponíveis. O híbrido usa apenas NER + BM25; embeddings permanecem como
baseline separado.

O relatório registra quantas consultas têm ao menos um documento relevante no
pool comum. Consultas sem julgamentos positivos no pool aparecem nos dados por
consulta, mas não entram nas médias de P@K, Recall, F1 e nDCG.

Os arquivos `hybrid_weight_sweep.json` e `.csv` avaliam NER de 0,0 a 1,0 em
passos de 0,1, sempre com `bm25_weight = 1 - ner_weight`.

Para preparar os datasets normalizados:

```bash
docker compose run --rm api python3 -m scripts.prepare_entity_datasets quati \
  --output /app/data/benchmarks/quati_entity
docker compose run --rm api python3 -m scripts.prepare_entity_datasets dbpedia \
  --output /app/data/benchmarks/dbpedia_entity --split dev
```

Cada importação limpa as tabelas de documentos, entidades e menções antes de
criar os índices do dataset atual:

```bash
docker compose run --rm api python3 -m scripts.import_normalized_benchmark \
  --source-dir /app/data/benchmarks/quati_entity \
  --dataset-id Quati-entity-queries-BM25 --ner-concurrency 16 --ner-retries 1
```

Os resultados arquivados podem ser importados na página **Experimentos** pelo
catálogo real da API. Os endpoints são `GET /api/experiments/runs` e
`POST /api/experiments/runs/import` com `{ "run_id": "AAAA-MM-DD/HH-MM-SS/dataset" }`.

O corpus sintético em `experiments/datasets/legal_retrieval_benchmark.json`
continua disponível apenas para testes unitários e validação rápida do pipeline;
ele não faz parte dos relatórios atuais.

Para a varredura híbrida:

```bash
docker compose run --rm -v "$PWD/experiments/runs/AAAA-MM-DD/HH-MM-SS/quati:/app/output" api \
  python3 -m scripts.run_hybrid_weight_sweep \
  --source-dir /app/data/benchmarks/quati_entity \
  --output-dir /app/output --top-k 10 --step 0.1
```

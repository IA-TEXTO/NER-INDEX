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
carregado no PostgreSQL, os três índices são reconstruídos e entram nos
rankings somente documentos do pool comum com NER, TF-IDF e embeddings
disponíveis. O híbrido usa apenas NER + TF-IDF; embeddings permanecem como
baseline separado.

Os arquivos `hybrid_weight_sweep.json` e `.csv` avaliam NER de 0,0 a 1,0 em
passos de 0,1, sempre com `tfidf_weight = 1 - ner_weight`.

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
  --dataset-id Quati-entity-queries --ner-concurrency 16 --ner-retries 1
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

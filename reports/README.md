# Relatórios

Cada execução deve ser arquivada por data e dataset:

```text
reports/
    └── AAAA-MM-DD/
        └── HH-MM-SS/
            └── dataset/
                └── relatorio.md
```

Os relatórios de entidade TF-IDF anteriores, mantidos como histórico, estão em:

`reports/2026-09-21/16-29-15/quati/relatorio.md`

`reports/2026-09-21/16-32-56/dbpedia_entity/relatorio.md`

Os pacotes compactados estão em:

`reports/archives/2026-09-21_16-29-15_quati.tar.gz`

`reports/archives/2026-09-21_16-32-56_dbpedia_entity.tar.gz`

Cada relatório registra o dataset, os parâmetros dos índices, o pool comum de
documentos com NER/BM25/embeddings, a tabela P@K/Recall/F1/nDCG, a varredura
dos pesos híbridos e as limitações metodológicas da avaliação.

A execução BM25 refeita em 22/09/2026 está em:

`reports/2026-09-22/08-21-54/quati_bm25/relatorio.md`

Os resultados, consultas, qrels, pesos testados e índices usados nessa execução
estão em `experiments/runs/2026-09-22/08-21-54/quati_bm25/`. O benchmark foi
executado em um banco Docker isolado, sem substituir o banco principal.

Na página **Experimentos**, o seletor “Testes arquivados disponíveis” consulta
`GET /api/experiments/runs` e importa uma execução por
`POST /api/experiments/runs/import`. O frontend lê os mesmos JSON/CSV
arquivados; não há resultados mockados nesse fluxo. A importação carrega as
consultas e os qrels junto com as métricas e ativa o corpus/NER/BM25/embeddings
do dataset selecionado antes de permitir a repetição.

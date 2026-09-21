# Relatórios

Cada execução deve ser arquivada por data e dataset:

```text
reports/
    └── AAAA-MM-DD/
        └── HH-MM-SS/
            └── dataset/
                └── relatorio.md
```

Os relatórios de entidade desta execução estão em:

`reports/2026-09-21/16-29-15/quati/relatorio.md`

`reports/2026-09-21/16-32-56/dbpedia_entity/relatorio.md`

Os pacotes compactados estão em:

`reports/archives/2026-09-21_16-29-15_quati.tar.gz`

`reports/archives/2026-09-21_16-32-56_dbpedia_entity.tar.gz`

Cada relatório registra o dataset, os parâmetros dos índices, o pool comum de
documentos com NER/TF-IDF/embeddings, a tabela P@K/Recall/F1/nDCG, a varredura
dos pesos híbridos e as limitações metodológicas da avaliação.

Na página **Experimentos**, o seletor “Testes arquivados disponíveis” consulta
`GET /api/experiments/runs` e importa uma execução por
`POST /api/experiments/runs/import`. O frontend lê os mesmos JSON/CSV
arquivados; não há resultados mockados nesse fluxo. A importação carrega as
consultas e os qrels junto com as métricas e ativa o corpus/NER/TF-IDF/embeddings
do dataset selecionado antes de permitir a repetição.

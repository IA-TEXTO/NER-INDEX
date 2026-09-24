# Cobertura NER — Ulysses-RFCorpus

**Execução:** `2026-09-22T12:36:52.964515+00:00`
**Execução no Docker:** sim
**Banco:** isolado do corpus ativo do BertIndex

## Corpus e protocolo

- Projetos indexados: **8,570**.
- Consultas de relevance feedback: **692**.
- Qrels preservados: **9,878**.
- Documentos solicitados pelos julgamentos, mas ausentes do arquivo original: **344**.
- O texto usado foi o campo `text` das proposições, sem OCR, pois o corpus já fornece texto digital.
- O NER foi executado novamente para todo o recorte e os resultados foram persistidos como `entities` e `entity_mentions`.

## Cobertura de entidades

| Indicador | Documentos | Cobertura |
|---|---:|---:|
| Qualquer entidade | 6,468 | 75.47% |
| PESSOA | 6,181 | 72.12% |
| LOCAL | 1,501 | 17.51% |
| PESSOA e LOCAL | 1,214 | 14.17% |

| Tipo | Entidades canônicas | Menções | Documentos com menção |
|---|---:|---:|---:|
| PESSOA | 6,300 | 17,198 | 6,181 |
| LOCAL | 1,396 | 5,506 | 1,501 |

## Interpretação

O corpus possui ampla presença de menções classificadas como PESSOA e presença mensurável de LOCAL, portanto é adequado para testar recuperação baseada em entidades nesses dois tipos. Esta medição é cobertura do indexador NER: não substitui uma avaliação de precisão/recall de extração, pois o corpus não foi usado aqui como anotação ouro de spans de entidade.

## Reprodução

```bash
docker compose run --rm --no-deps -e POSTGRES_DB=bertindex_ulysses_rf_eval api python3 -m scripts.run_ner_entity_coverage \
  --source-dir /app/data/benchmarks/ulysses_rf \
  --output-dir /app/experiments/runs/2026-09-22/09-20-00/ulysses_rf_entity_coverage \
  --concurrency 16 --retries 2
```

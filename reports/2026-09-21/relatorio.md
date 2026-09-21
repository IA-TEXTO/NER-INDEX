# Relatório de avaliação — BertIndex

**Data:** 2026-09-21  
**Execução:** Docker, container `ner-indexer-api`  
**Dataset:** `bertindex-legal-documental-ptbr-v2`, versão 2  
**Corpus:** 30 documentos  
**Consultas:** 24  
**K:** 1, 3, 5 e 10

## Objetivo

Comparar NER, TF-IDF, Hybrid e Embeddings na recuperação de documentos,
utilizando Precision@K como métrica principal. A avaliação mede ranking de
documentos. Ela não mede diretamente se o NER identificou corretamente uma
pessoa, local ou span.

## Configuração

- NER threshold: 90.
- Hybrid: NER 0,50 e TF-IDF 0,50.
- TF-IDF: unigramas e bigramas, stopwords em português e cosine similarity.
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Embeddings: vetores normalizados com dimensão 384.
- `min_score=0,0` durante a avaliação para não cortar candidatos antes do
  ranking.
- Precision@K: documentos relevantes recuperados nos K primeiros dividido por
  K.

## Resultados globais

| Método | P@1 | P@3 | P@5 | P@10 |
|---|---:|---:|---:|---:|
| NER | 0,3750 | 0,2917 | 0,2000 | 0,1000 |
| TF-IDF | 1,0000 | 0,4167 | 0,2500 | 0,1250 |
| Hybrid | 1,0000 | 0,4167 | 0,2500 | 0,1250 |
| Embeddings | 0,8750 | 0,3472 | 0,2250 | 0,1208 |

## Recall e F1

| Método | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| NER | 0,3264 | 0,7083 | 0,7917 | 0,7917 |
| TF-IDF | 0,8889 | 1,0000 | 1,0000 | 1,0000 |
| Hybrid | 0,8889 | 1,0000 | 1,0000 | 1,0000 |
| Embeddings | 0,7639 | 0,8819 | 0,9444 | 0,9861 |

| Método | F1@1 | F1@3 | F1@5 | F1@10 |
|---|---:|---:|---:|---:|
| NER | 0,3403 | 0,4000 | 0,3110 | 0,1745 |
| TF-IDF | 0,9236 | 0,5708 | 0,3904 | 0,2187 |
| Hybrid | 0,9236 | 0,5708 | 0,3904 | 0,2187 |
| Embeddings | 0,7986 | 0,4861 | 0,3562 | 0,2123 |

## Resultados por tipo de consulta em P@3

| Tipo | NER | TF-IDF | Hybrid | Embeddings |
|---|---:|---:|---:|---:|
| Entidade | 0,3333 | 0,3333 | 0,3333 | 0,2222 |
| Lexical | 0,3333 | 0,3889 | 0,3889 | 0,3889 |
| Múltiplos relevantes | 0,5556 | 0,7778 | 0,7778 | 0,4444 |
| Semântica | 0,1944 | 0,3611 | 0,3611 | 0,3333 |

## Pesos do Hybrid

Foi testada uma varredura de pesos de NER entre 0,0 e 1,0, em passos de 0,1.
Todos os pesos produziram os mesmos valores médios de P@K neste benchmark.
Assim, a fusão alterou os scores, mas não alterou a composição do Top-K.

## Interpretação

TF-IDF apresentou o melhor desempenho geral porque as consultas possuem forte
correspondência lexical com os documentos. O uso de bigramas ajuda a preservar
expressões jurídicas, como `regularização fundiária`, `dívida ativa` e
`prisão preventiva`.

Hybrid empatou com TF-IDF. Isso mostra que, neste corpus, o ranking lexical já
era suficientemente forte para colocar os documentos relevantes nas primeiras
posições. O resultado não invalida a estratégia Hybrid em outros corpora.

NER apresentou menor precisão, especialmente em consultas semânticas, porque
essas consultas nem sempre contêm entidades suficientes para orientar a busca.
Embeddings ficou entre NER e TF-IDF, recuperando relações semânticas, mas
também documentos juridicamente próximos que não eram relevantes segundo o
ground truth.

## Limitações

- O dataset possui somente 30 documentos e 24 consultas.
- Os textos são sintéticos e controlados.
- O benchmark não mede erros de OCR.
- O NER da consulta depende de uma API externa.
- As entidades do corpus foram importadas com anotações determinísticas.
- A avaliação mede recuperação de documentos, não reconhecimento de entidades.
- A relevância é binária.
- MAP, MRR e nDCG não foram calculados nesta rodada.

## Conclusão

Neste benchmark, o resultado agregado foi:

```text
TF-IDF ≈ Hybrid > Embeddings > NER
```

TF-IDF e Hybrid alcançaram P@1 de 1,0 e P@3 de 0,4167. Embeddings alcançou
P@1 de 0,8750 e P@3 de 0,3472. NER alcançou P@1 de 0,3750 e P@3 de 0,2917,
mantendo como principal vantagem a explicabilidade por entidades e menções.

## Artefatos

- `experiments/runs/2026-09-21/legal_benchmark_2026-09-21.json`
- `experiments/runs/2026-09-21/legal_benchmark_summary_2026-09-21.csv`
- `experiments/runs/2026-09-21/legal_benchmark_hybrid_weight_sweep_2026-09-21.json`

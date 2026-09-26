# Arquitetura, busca e experimentos do BertIndex

Este documento descreve a implementação atual do BertIndex: persistência,
indexação, rankings, experimentos normais e o Sweep completo de Hybrid.

## Visão geral

O sistema possui três estratégias independentes de recuperação:

- **NER / Entity Search**: busca por entidades nomeadas indexadas.
- **BM25**: busca lexical sobre o texto integral dos documentos.
- **Embeddings**: busca semântica em índice separado.

O **Hybrid** é a fusão explicável entre NER e BM25; não é um modelo de
embeddings e não possui um índice próprio.

```text
consulta
  ├─ extração NER ────────> ranking por entidades
  ├─ análise lexical ─────> ranking BM25
  └─ embeddings opcional ─> ranking semântico

ranking NER + ranking BM25 ─> fusão Hybrid ─> ranking final
```

Há dois fluxos independentes na interface:

1. **Experimentos**: comparação normal entre NER, BM25, Hybrid e embeddings.
2. **Sweep completo**: descoberta de parâmetros apenas para Hybrid, com
   BERTimbau LeNER-Br.

## Componentes do código

| Camada | Arquivos principais | Responsabilidade |
|---|---|---|
| API | `app/main.py`, `app/api/routes/` | Rotas FastAPI de documentos, índices, busca e experimentos. |
| Corpus | `app/db/models.py`, `app/services/corpus_service.py` | Isolamento dos dados por corpus. |
| NER | `app/services/ner_client.py`, `app/services/ner_index_service.py` | Extração e persistência de entidades. |
| Busca NER | `app/services/entity_index_score.py` | Similaridade, TF, IDF e explicações. |
| BM25 | `app/services/bm25_service.py` | Índice lexical por corpus. |
| Hybrid | `app/services/hybrid_service.py` | Fusão dos scores NER e BM25. |
| Avaliação | `app/services/evaluation_service.py` | Precision, Recall, F1 e nDCG. |
| Experimentos | `frontend/src/pages/experiments.tsx` | Comparações, gráficos e arquivos de execução. |
| Sweep | `scripts/parameter_sweep.py`, `scripts/run_full_parameter_sweep.py` | Grade completa e escolha da melhor configuração. |

## Persistência e isolamento de corpus

Documentos, entidades e índices são separados por `corpus_id`.

| Tabela | Função |
|---|---|
| `corpora` | Título, corpus ativo e metadados do NER, incluindo provedor e limiar de agrupamento. |
| `documents` | Texto contínuo, título e `external_id`; esse identificador é usado pelos qrels. |
| `entities` | Entidades canônicas por corpus, com tipo, valor e forma normalizada. |
| `entity_mentions` | Ocorrências das entidades, com posições, contexto e confiança. |

O par `(corpus_id, external_id)` é único em `documents`. A combinação
`(corpus_id, type, normalized_value)` é única em `entities`. Os artefatos BM25
e de embeddings também são mantidos por corpus; um ranking não deve misturar
documentos de um corpus com índices de outro.

## Indexação NER

O Sweep força o provedor `bertimbau-lenerbr`, que usa BERTimbau LeNER-Br local.
Quando `NER_DEVICE=cuda`, o modelo usa GPU.

A reindexação em `rebuild_ner_index_for_corpus` executa:

1. leitura de todos os documentos do corpus;
2. extração de entidades e posições no texto;
3. agrupamento de variações textuais de entidades do mesmo tipo;
4. substituição de entidades e menções persistidas somente após extração bem
   sucedida;
5. atualização dos metadados com provedor e limiar usados.

O limiar de agrupamento é um parâmetro de **indexação**: ele decide se duas
variações usam a mesma entidade canônica. Alterá-lo exige reindexação. O
threshold NER da busca é um parâmetro separado e não altera dados persistidos.

### Entidades da consulta

`extract_query_entities` tenta primeiro o NER. Se nenhuma entidade for
encontrada, ou se o NER falhar, ele gera termos de fallback a partir de nomes,
tokens em maiúscula e tokens numéricos. O fallback afeta apenas a consulta; ele
não altera a indexação dos documentos.

No Sweep, todas as consultas passam pelo BERTimbau uma única vez antes da
grade. Assim, configurações diferentes não recebem extrações diferentes da
mesma consulta.

## Como os rankings são calculados

### Ranking NER: EntityIndexScore

Entidades da consulta são comparadas com entidades indexadas do mesmo tipo. Se
a consulta tiver rótulo, entidades de tipo diferente são descartadas. A
similaridade precisa superar o threshold NER da busca.

Para a melhor correspondência de cada entidade em um documento:

```text
IDF = log(N / df)
peso_da_entidade = similaridade × TF × IDF
EntityScore = soma(pesos) / quantidade_de_entidades_da_consulta
```

`N` é a quantidade de documentos do corpus, `df` o número de documentos que
contêm a entidade e `TF` a quantidade de menções no documento. A confiança da
extração é guardada como proveniência, mas não entra no score nem filtra
candidatos.

Para a fusão Hybrid, o score NER bruto é limitado a uma escala de 0 a 1:

```text
ner_score = EntityScore / (1 + EntityScore)
```

A resposta NER preserva `entity_score`, TF, IDF, similaridade, entidades
correspondentes e explicações para auditoria.

### Ranking BM25

`BM25Service.search_db` confirma se o artefato em disco corresponde ao corpus e
o reconstrói se necessário. A busca usa o texto contínuo dos documentos. O
score devolvido para a fusão é normalizado pelo melhor score da consulta; o
valor bruto continua disponível em `bm25_score`.

No Sweep completo, BM25 usa `min_score=0` e recebe até o tamanho total do
corpus. Isso evita remover um candidato que possa ser promovido pela fusão
Hybrid.

### Fusão Hybrid

`HybridSearchService.fuse` une documentos presentes em pelo menos uma fonte e
normaliza os pesos antes de combinar os scores:

```text
w_ner'  = w_ner  / (w_ner + w_bm25)
w_bm25' = w_bm25 / (w_ner + w_bm25)
score_hybrid = w_ner' × ner_score + w_bm25' × bm25_score
```

No Sweep, os pesos já são complementares e somam 1. O ranking usa o score não
arredondado e `document_id` como desempate determinístico. A resposta inclui
score, contribuições, ranks de origem, fonte e explicação. Uma fonte com peso
zero não insere candidatos no ranking.

## Rotas relevantes

| Rota | Uso |
|---|---|
| `GET /api/search/text` | Busca NER com threshold e corpus opcionais. |
| `POST /api/search/bm25` | Busca BM25. |
| `POST /api/search/combined` | Hybrid ou rankings NER/BM25 separados. |
| `POST /api/search/embeddings` | Busca semântica independente. |
| `GET /api/experiments/collections` | Catálogo de corpora persistidos. |
| `POST /api/experiments/full-parameter-sweep` | Inicia o Sweep em segundo plano. |
| `GET /api/experiments/full-parameter-sweep/{job_id}` | Consulta status. |
| `GET /api/experiments/full-parameter-sweep/{job_id}/results` | Lê o relatório concluído. |

Na rota combinada, NER e BM25 são executados em paralelo. BM25 abre uma sessão
SQLAlchemy própria, pois sessões não são compartilhadas entre threads.

## Experimentos normais: comparação entre modelos

A aba **Experimentos** preserva a finalidade de comparar métodos: NER, BM25,
Hybrid e busca por embeddings. O usuário escolhe o corpus, os métodos, o
`topK`, os pesos e os parâmetros de busca; em seguida, a página executa as
consultas definidas pelo protocolo do corpus e mostra tabelas e gráficos por
método. Ela também permite executar uma faixa de configurações e arquivar uma
execução para consulta posterior.

### Escopo de recuperação e comparabilidade

Toda execução nova da aba normal consulta o corpus inteiro, para NER, BM25,
Hybrid e embeddings. Metadados de pools antigos são preservados apenas para
auditoria de arquivos já salvos; eles não filtram uma nova busca. Com isso, o
ranking Hybrid não muda quando outros métodos são marcados na comparação.

O `corpus_id` selecionado é enviado em cada chamada NER, BM25, embeddings e
Hybrid. A execução não depende do corpus global ativo na API; ativar ou usar
outro corpus em outra tela não troca o corpus de um experimento já preparado.

A aba normal reproduz a avaliação do Sweep completo quando usa o mesmo corpus
já indexado, `topK = 10`, score mínimo zero, threshold e pesos. Deixar somente
**Hybrid** marcado facilita inspecionar essa reprodução, mas não altera o
escopo do corpus.

### Métricas apresentadas nessa aba

Para P@K, a implementação usa somente consultas com pelo menos um documento
relevante no qrels e considera relevante `relevance_score >= 1`. Para cada
consulta, `P@K = acertos relevantes nos primeiros K / K`; portanto, se a busca
retorna menos de K resultados, o denominador continua sendo K. Os valores por
consulta são arredondados a seis casas antes da média, para espelhar o cálculo
do executor de Sweep.

A página normal pode exibir outras medidas disponíveis no corpus e os gráficos
comparativos de todos os métodos. Elas são úteis para análise exploratória, mas
não definem o vencedor da nova busca de configuração.

O **Sweep de pesos** da página normal é o recorte reproduzível do Sweep
completo para a indexação e o threshold que já estão aplicados ao corpus. Ele
executa somente Hybrid, fixa `topK = 10` e score mínimo zero, testa pesos NER
de 10% a 50% em passos de 10 e seleciona o vencedor por P@10. P@1, P@3, P@5 e
a média de P@K continuam disponíveis apenas como diagnóstico. A tabela e o
gráfico do sweep normal usam P@10 para ordenar e destacar a melhor linha; F1,
Recall e nDCG permanecem informativos, sem alterar a escolha.

## Sweep completo: busca da melhor configuração Hybrid

A aba **Sweep completo** é separada dos experimentos normais. Ela serve
exclusivamente para encontrar a melhor configuração do método Hybrid com
BERTimbau; não compara NER, BM25 ou embeddings como modelos independentes e
não depende do histórico de execuções anteriores.

Ao iniciar o trabalho, a API valida o corpus, o protocolo de consultas/qrels,
a disponibilidade do índice BM25 e a configuração do provedor BERTimbau. O
corpus selecionado é ativado e o processamento é colocado em segundo plano. O
status é consultado pela página até a geração do relatório. Os trabalhos em
andamento ficam em memória, de modo que reiniciar a API interrompe trabalhos
que ainda não terminaram; os relatórios já concluídos permanecem gravados.

### Grade obrigatória

Cada combinação é formada por três dimensões:

| Parâmetro | Valores | Quantidade |
|---|---:|---:|
| Threshold da busca NER | 50, 60, 70, 80, 90, 100 | 6 |
| Semelhança de agrupamento na indexação | 60, 70, 80, 90, 100 | 5 |
| Peso NER no Hybrid | 10, 20, 30, 40, 50% | 5 |

O peso BM25 é sempre o complemento: `peso_bm25 = 100 - peso_ner`. Assim, por
exemplo, NER 30% significa BM25 70%. O total é `6 × 5 × 5 = 150`
configurações, todas executadas. Não há amostragem nem interrupção antecipada
por desempenho.

O `topK` de avaliação é fixo em 10, a pesquisa considera score mínimo zero e o
método é sempre `hybrid`, usando `bertimbau-lenerbr` para extrair entidades.
Essas escolhas são intencionais: o Sweep procura a melhor parametrização do
Hybrid, não a melhor família de modelos.

### Execução da grade

O executor primeiro carrega uma vez as consultas e os qrels do corpus. Para
cada um dos cinco thresholds de agrupamento, ele reindexa todo o corpus com
BERTimbau e atualiza os metadados da coleção. Nessa indexação, entidades iguais
ou suficientemente semelhantes são agrupadas conforme o threshold da coluna
`entity_similarity` descrito acima.

Depois da indexação de um grupo, a busca BM25 é preparada contra o corpus
inteiro e, para cada consulta, são calculados os scores de entidade para os seis
thresholds de busca. Esses resultados são reutilizados nas cinco distribuições
de pesos daquele mesmo agrupamento. Consequentemente, cada agrupamento produz
`6 × 5 = 30` configurações Hybrid, totalizando as 150 prometidas.

Ao final, o vencedor é aplicado novamente ao índice. Por isso, uma execução
completa faz seis indexações: cinco durante a grade e uma última para deixar o
corpus no estado da configuração vencedora. Quando há empate no P@10, a
primeira configuração na ordem determinística da grade é escolhida.

### Avaliação e critério de vitória

Para cada configuração e cada consulta válida, o executor combina os rankings
NER e BM25, ordena os documentos pelo score Hybrid e examina os primeiros dez.
O qrels é a fonte de verdade da relevância: um resultado conta como acerto se o
documento tiver `relevance_score >= 1` para aquela consulta.

São calculadas quatro precisões:

```text
P@1  = relevantes nos 1 primeiros / 1
P@3  = relevantes nos 3 primeiros / 3
P@5  = relevantes nos 5 primeiros / 5
P@10 = relevantes nos 10 primeiros / 10
```

Consultas que não possuem nenhum documento positivo no qrels não entram na
média. Para as demais, cada P@K individual é arredondado a seis casas; então o
programa calcula a média macro por K entre as consultas. A média aritmética
das quatro métricas também é preservada para análise:

```text
mean_p_at_k = (mean(P@1) + mean(P@3) + mean(P@5) + mean(P@10)) / 4
```

Porém, a configuração vencedora é exclusivamente a de maior `P@10`. Em caso de
empate, vale a primeira configuração na ordem determinística da grade. A média
de P@K, Recall, F1, NDCG, latência, score de embeddings e métricas de métodos
puros não participam da decisão. O relatório registra todas as P@K e a média
descritiva para tornar a escolha auditável.

## Resultados, relatórios e gráficos

### Relatório de experimentos normais

Ao usar **Salvar + relatório**, o sistema cria
`reports/AAAA-MM-DD/HH-MM-SS/<nome>/relatorio.md` e preserva também os arquivos
brutos em `experiments/runs/...`. O Markdown exporta todas as tabelas do run:

- métricas agregadas de cada método, com P@1, P@3, P@5, P@10, média de P@K,
  Recall, F1 e nDCG;
- todas as linhas do sweep de pesos, incluindo os quatro P@K e a média;
- métricas por consulta;
- rankings recuperados, com consulta, método, documento, posição e scores;
- consultas e julgamentos de relevância (qrels).

Os mesmos dados permanecem em JSON e nos CSV `summary`, `per_query`,
`results`, `queries` e `qrels`, para auditoria fora da interface.

### Relatório do Sweep completo

O resultado do Sweep tem `report_version = 3` e contém a identificação do
corpus, o protocolo de avaliação, a descrição da grade, as 150 linhas de
resultado, a melhor configuração e a contagem de indexações. Arquivos JSON,
CSV e Markdown são gravados em uma pasta por execução, no formato:

```text
experiments/runs/AAAA-MM-DD/HH-MM-SS/full-parameter-sweep-<id>/
```

O JSON preserva detalhes suficientes para auditoria. O CSV facilita abrir ou
agrupar os resultados externamente; `full_parameter_sweep.md` contém a tabela
completa das 150 configurações e uma tabela separada para a vencedora. A
interface exige a versão atual do relatório e mostra os resultados organizados em tabela, a configuração
vencedora e gráficos de P@1, P@3, P@5, P@10 e da média descritiva. Os gráficos
de tendência e o ranking de configurações usam P@10, que é a métrica de
seleção. Relatórios antigos não são reinterpretados como se obedecessem a esse
protocolo; devem ser executados novamente.

## Como repetir uma avaliação

Pela interface, abra **Sweep completo**, escolha um corpus que possua documentos,
consultas e qrels, e inicie o teste. A tela informa o progresso, o número de
configurações processadas e, ao concluir, permite inspecionar todos os
resultados e seus gráficos.

Para repetir a configuração vencedora na aba **Experimentos**, selecione o
mesmo corpus, marque apenas `Hybrid` e informe exatamente:

- `topK = 10`;
- score mínimo `0`;
- o threshold de busca vencedor;
- os pesos NER e BM25 vencedores.

O corpus deve permanecer indexado com a similaridade de agrupamento vencedora.
Isso acontece automaticamente ao término do Sweep. Se uma nova indexação tiver
sido feita depois, reexecute ou reindexe com o valor registrado no relatório.
Selecionar outros métodos na aba normal não reduz o escopo do Hybrid: todos os
modelos continuam consultando o corpus inteiro. Para isolar visualmente a
reprodução, ainda é recomendável deixar somente Hybrid marcado.

Também existe o executor de linha de comando:

```bash
python3 -m scripts.run_full_parameter_sweep \
  --source-dir data/benchmarks/quati_entity \
  --output-dir experiments/full-parameter-sweep
```

Ele executa a mesma grade e aplica a mesma fórmula de seleção. Antes de uma
comparação reproduzível, é importante registrar a versão do corpus, os qrels e
o commit do código, pois alterações em documentos, julgamentos, modelo ou
tokenização podem mudar as métricas.

## Verificação automatizada

Os testes de Sweep conferem a dimensão de 150 combinações, os valores da
grade, todos os P@K, a seleção do vencedor por P@10 e o formato do relatório. Os
testes do serviço de arquivamento conferem a preservação de P@1, P@3, P@5,
P@10, média, tabelas por consulta, rankings, consultas e qrels no relatório
dos experimentos normais. Os comandos focados são:

```bash
python3 -m unittest tests.test_full_parameter_sweep \
  tests.test_experiment_archive_service

cd frontend && npm run build
```

O conjunto completo de testes Python exige todas as dependências do backend
instaladas. Em ambientes mínimos, testes que importam bibliotecas como FastAPI,
NumPy, RapidFuzz, HTTPX ou Joblib podem falhar antes de executar; isso indica
dependência ausente no ambiente, não uma diferença nas regras de avaliação.

## Limites e cuidados de interpretação

- O score Hybrid depende tanto dos índices como da normalização usada antes da
  combinação; comparar valores brutos de NER e BM25 isoladamente não substitui
  a execução real.
- Similaridade de indexação e threshold de busca controlam momentos diferentes
  do pipeline e devem ser informados juntos ao relatar uma configuração.
- O Sweep é computacionalmente caro porque reindexa o corpus com BERTimbau.
  Progresso, resultados parciais e relatórios devem ser usados para acompanhar
  a execução, sem alterar o corpus concorrente durante o teste.
- P@10 é o critério único de seleção. Uma configuração vencedora nesse critério
  pode não ser a preferível para outro objetivo, como recall, diversidade ou
  menor tempo de resposta.

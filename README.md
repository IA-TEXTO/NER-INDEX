# BertIndex

**BertIndex** é uma plataforma experimental de Recuperação de Informação para comparar estratégias de busca sobre o mesmo corpus documental e o mesmo texto produzido pelo OCR.

Para a descrição técnica completa da arquitetura, dos rankings e do protocolo
dos experimentos, consulte [DOCUMENTACAO_TECNICA.md](DOCUMENTACAO_TECNICA.md).

O projeto mantém três estratégias independentes:

- **NER / Entity Search**: recuperação baseada em entidades nomeadas, como pessoas e locais;
- **BM25 Okapi**: recuperação lexical baseada em frequência de termos, frequência no corpus e comprimento dos documentos;
- **Hybrid Search**: combinação explicável dos scores NER e BM25 com pesos configuráveis.

O objetivo é permitir experimentos reproduzíveis para comparar precisão, recall, F1 e qualidade do ranking, mantendo a explicabilidade de cada método.

## Visão geral

O pipeline principal é:

```text
Documento
   │
   ▼
Upload FastAPI
   │
   ▼
OCR remoto dedicado
   │
   ▼
documents.content  (texto contínuo do documento)
   ├─────────────────────────────┐
   ▼                             ▼
NER                         BM25 Okapi
   │                             │
normalização                    pré-processamento lexical
   │                             │
entities + entity_mentions      índice invertido de frequências de termos
   │                             │
PostgreSQL                      índice persistido em data/bm25
   └──────────────┬──────────────┘
                  ▼
           Busca Hybrid opcional
```

Cada documento é tratado como um único texto contínuo. O sistema não usa página como unidade de indexação e não cria estruturas `page` ou `page_number`.

## Objetivo científico

NER e BM25 recebem o mesmo `documents.content`, produzido pelo mesmo OCR. Isso permite atribuir diferenças de recuperação ao método de indexação, reduzindo a influência de diferenças no texto de entrada.

O projeto foi organizado para responder perguntas como:

- NER recupera melhor documentos que contêm nomes de pessoas e locais?
- BM25 recupera melhor documentos por correspondência lexical?
- A combinação dos métodos melhora o ranking?
- Qual combinação de pesos NER/BM25 apresenta melhor desempenho?

O frontend permite executar várias consultas, comparar os métodos simultaneamente, variar pesos e exportar os resultados. Métricas de relevância só são calculadas quando o pesquisador informa julgamentos de relevância.

## Tecnologias

### Backend

- Python, FastAPI e Uvicorn;
- PostgreSQL, SQLAlchemy e psycopg;
- serviço OCR remoto com GPU (`OCR_API_URL`);
- RapidFuzz;
- Docker e Docker Compose.

### Frontend

- React, TypeScript e Vite;
- Tailwind CSS;
- React Query;
- Recharts;
- Lucide Icons;
- Nginx para servir o build de produção.

## Estrutura do projeto

```text
Bertindex/
├── app/
│   ├── api/routes/
│   │   ├── documents.py       # Upload, OCR, NER e indexação
│   │   ├── search.py          # Busca NER
│   │   ├── bm25.py            # Busca e rebuild BM25
│   │   └── hybrid.py          # Busca híbrida e rankings separados
│   ├── core/config.py
│   ├── db/
│   │   ├── database.py
│   │   └── models.py
│   └── services/
│       ├── entity_normalizer.py
│       ├── hybrid_service.py
│       ├── index_service.py
│       ├── ner_client.py
│       ├── ocr_service.py
│       └── bm25_service.py
├── frontend/
│   ├── src/api/               # Camada HTTP centralizada
│   ├── src/components/
│   ├── src/hooks/
│   ├── src/pages/
│   ├── Dockerfile
│   └── nginx.conf
├── tests/
├── data/                      # Dados locais, ignorados pelo Git
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Pré-requisitos

Para executar a configuração completa:

- Docker;
- Docker Compose v2;
- NVIDIA Container Toolkit;
- GPU NVIDIA compatível com CUDA para o NER local;
- acesso ao serviço OCR configurado em `OCR_API_URL`;
- acesso à internet no primeiro uso para baixar os pesos do NER local.

O serviço `api` usa `gpus: all` porque o NER padrão usa PyTorch CUDA. O OCR é
executado pelo serviço dedicado configurado em `OCR_API_URL`, o que evita que
Paddle e PyTorch carreguem bibliotecas CUDA incompatíveis no mesmo processo.

## Configuração

Crie o arquivo de ambiente local a partir do exemplo:

```bash
cp .env.example .env
```

Variáveis disponíveis:

| Variável | Descrição |
|---|---|
| `POSTGRES_DB` | Nome do banco PostgreSQL |
| `POSTGRES_USER` | Usuário do banco |
| `POSTGRES_PASSWORD` | Senha local do banco |
| `POSTGRES_HOST` | Host do PostgreSQL no Compose, normalmente `postgres` |
| `POSTGRES_PORT` | Porta interna do PostgreSQL, normalmente `5432` |
| `OCR_PROVIDER` | Provedor de OCR; use `remote-api` |
| `OCR_API_URL` | Endpoint do OCR dedicado, com rota `POST /ocr/pdf` |
| `OCR_TIMEOUT_SECONDS` | Tempo máximo do OCR remoto por arquivo, padrão `180` |
| `NER_PROVIDER` | NER padrão: `bertimbau-lenerbr` (GPU) ou `remote-api` |
| `NER_MODEL_NAME` | Repositório Hugging Face usado pelo BERTimbau LeNER-Br |
| `NER_DEVICE` | Dispositivo do NER; use `cuda` para a GPU NVIDIA |
| `NER_API_URL` | URL opcional da API usada somente por `remote-api` |
| `CORS_ORIGINS` | Origens permitidas para desenvolvimento local |
| `BM25_INDEX_DIR` | Diretório opcional do índice BM25; padrão `/app/data/bm25` |

Nunca publique `.env`, senhas, tokens, documentos ou índices persistidos no repositório. O `.gitignore` já exclui esses arquivos.

## Executar com Docker Compose

Suba PostgreSQL, API e frontend:

```bash
docker compose up -d --build
```

Serviços:

| Serviço | Endereço |
|---|---|
| Frontend | http://localhost:5173 |
| Health do frontend | http://localhost:5173/health |
| API | http://localhost:8008 |
| Swagger | http://localhost:8008/docs |
| PostgreSQL publicado localmente | `localhost:5435` |

O frontend de produção usa `/backend` como URL da API. O Nginx encaminha esse caminho internamente para o serviço Docker `api:8000`. Assim, o navegador usa a mesma origem do frontend e não depende de `localhost:8008` ou de CORS para as requisições de produção.

Verificar o estado dos containers:

```bash
docker compose ps
```

Acompanhar logs:

```bash
docker compose logs -f api
docker compose logs -f frontend
```

Parar os serviços:

```bash
docker compose down
```

## Indexação de documentos

O endpoint de upload executa o pipeline real:

```text
Upload
  → OCR
  → limpeza do texto
  → NER
  → normalização de entidades
  → índice NER
  → rebuild completo do índice BM25
  → rebuild completo de embeddings (quando EMBEDDING_AUTO_REBUILD=true)
```

Formatos aceitos: PDF, PNG, JPG/JPEG, WEBP e TIFF.

### Pela interface

1. Abra http://localhost:5173;
2. acesse **Documentos**;
3. arraste os arquivos ou selecione-os;
4. aguarde o OCR, NER e BM25 terminarem.

### Pela API

```bash
curl -X POST http://localhost:8008/api/documents/index \
  -F "file=@./documento.pdf"
```

Quando o upload passa pelo frontend em produção:

```bash
curl -X POST http://localhost:5173/backend/api/documents/index \
  -F "file=@./documento.pdf"
```

O proxy Nginx aceita arquivos de até 100 MB e possui timeout ampliado para OCR e indexação.

### Listar o corpus persistido

A página **Documentos** consulta o banco por meio de `GET /api/documents`.
O endpoint não devolve o conteúdo OCR; retorna metadados, paginação e o estado
dos índices de corpus:

```bash
curl 'http://localhost:8008/api/documents?limit=100&offset=0'
```

As flags `bm25_indexed` e `embeddings_indexed` indicam que os artefatos
persistidos do índice correspondente existem para o corpus. Elas não são
colunas adicionadas à tabela NER `documents`.

## Índice NER

### Modelo e reindexação

O padrão é `pierreguillou/ner-bert-base-cased-pt-lenerbr`: BERTimbau base
especializado no corpus jurídico brasileiro LeNER-Br. Ele reconhece
`PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO` e `JURISPRUDENCIA` e
roda localmente na GPU. Os pesos são baixados e mantidos no cache do container
no primeiro uso.

Na página **Indexação**, selecione o NER, escolha a **base a reindexar** e
clique em **Aplicar e reindexar**.
A troca é persistida no metadado de cada corpus apenas depois de uma extração
bem-sucedida; consultas futuras usam automaticamente o mesmo modelo. A opção
**Reindexar todas as bases persistidas** reaplica o modelo a cada corpus. A
reindexação altera apenas `entities` e `entity_mentions`: BM25 e embeddings
continuam válidos porque o texto OCR em `documents.content` não muda.

Também é possível automatizar a operação pela API:

```bash
curl http://localhost:8008/api/documents/ner/models
curl -X POST http://localhost:8008/api/documents/ner/reindex \
  -H 'Content-Type: application/json' \
  -d '{"provider":"bertimbau-lenerbr","all_corpora":true}'
```

O índice NER mantém as estruturas existentes:

### `documents`

`id`, `external_id`, `title`, `content`, `file_path` e `created_at`.

### `entities`

`id`, `type`, `value` e `normalized_value`.

Existe uma restrição única em `(type, normalized_value)` para representar variantes equivalentes por uma entidade canônica.

### `entity_mentions`

`id`, `document_id`, `entity_id`, `start_position`, `end_position`, `confidence` e `context`.

O `EntityNormalizer` pertence ao índice NER. Ele não é utilizado no BM25.

### Ranking de entidades: `EntityIndexScore`

O módulo `app/services/entity_index_score.py` usa uma representação
Bag-of-Entities para ordenar documentos NER sem usar a confiança retornada pelo
modelo. A confiança permanece apenas como proveniência da extração na tabela
`entity_mentions`; ela não entra no ranking.

Para cada entidade da consulta, o serviço compara somente entidades do documento
com o mesmo `label` (`PESSOA`, `LOCAL` etc.), normaliza texto em minúsculas, sem
acentos e sem caracteres especiais, e aceita correspondências fuzzy acima do
limiar configurado. A correspondência `João Silva` → `João da Silva`, por
exemplo, recebe similaridade alta; labels distintos são ignorados.

O peso da melhor entidade correspondente no documento é:

```text
entity_weight = similarity_score × TF × IDF
IDF = log(total_documentos / documentos_com_a_entidade)
EntityScore = soma(entity_weight) / quantidade_de_entidades_da_consulta
```

`TF` é a quantidade de menções da entidade no documento e a frequência de
documento do IDF é calculada com documentos distintos. A API retorna o
`entity_score` bruto, `entity_score_explanation` com similaridade, TF, IDF e
peso de cada entidade. O campo `score` é transformado em
`entity_score / (1 + entity_score)` para combinar com BM25 sem que o score NER
ultrapasse 1; o valor bruto continua disponível para auditoria. Cada explicação
deixa explícito que `uses_ner_confidence` é `false`.

## Índice BM25

O serviço em `app/services/bm25_service.py` implementa BM25 Okapi. O
pré-processamento aplica Unicode NFKD, remoção de acentos e pontuação,
minúsculas, tokenização por espaços, stopwords em português e bigramas
adjacentes junto com os unigramas. Stemming, lematização, fuzzy matching e o
`EntityNormalizer` do NER não são usados. Assim, `João` e `Neiva` são termos
lexicais; o método não sabe que `João Neiva` é uma entidade `LOCAL`.

O índice guarda IDs e tokens/frequências do documento para reconstruir as
estatísticas BM25. Os artefatos são `bm25_index.json` e
`bm25_metadata.json` em `data/bm25/`. Uma assinatura do conteúdo detecta
alterações no corpus. Como o IDF depende do corpus inteiro, o serviço reconstrói
o índice completo quando detecta uma mudança, priorizando consistência
experimental. Os parâmetros padrão são `k1=1.5` e `b=0.75`.

A API devolve o score Okapi bruto em `bm25_score` e também um score entre 0 e 1
normalizado pelo maior resultado da consulta em `score`. A fusão NER+BM25 usa
essa escala normalizada; os pesos, portanto, são relativos ao conjunto de
resultados de cada consulta e não devem ser tratados como calibração universal.

Buscar, consultar estado e reconstruir o índice:

```bash
curl -X POST http://localhost:8008/api/search/bm25 \
  -H 'Content-Type: application/json' \
  -d '{"query":"João Neiva","top_k":10,"min_score":0.0}'
curl http://localhost:8008/api/search/bm25/status
curl -X POST http://localhost:8008/api/search/bm25/rebuild
```

`min_score` é um controle experimental sobre o score normalizado, sem valor
universal de relevância. Os relatórios TF-IDF anteriores permanecem preservados
como histórico metodológico; os endpoints e a interface atuais usam BM25.

## Índice de embeddings

O índice semântico é independente dos índices NER e BM25. Ele utiliza
sentence-transformers com o modelo multilíngue configurável:

~~~text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
~~~

O modelo codifica o documents.content completo em vetores normalizados. A
consulta também é codificada pelo mesmo modelo e os documentos são ordenados
por cosine similarity. O método não usa EntityNormalizer, fuzzy matching ou
o score do NER.

Os arquivos persistidos em data/embeddings/ são:

~~~text
embedding_matrix.npy
embedding_document_ids.json
embedding_metadata.json
~~~

A assinatura do corpus é armazenada nos metadados. Quando o corpus muda, uma
busca pode reconstruir o índice completo; também é possível reconstruí-lo
explicitamente:

~~~bash
curl -X POST http://localhost:8008/api/search/embeddings/rebuild
~~~

Consultar status:

~~~bash
curl http://localhost:8008/api/search/embeddings/status
~~~

Buscar documentos semanticamente:

~~~bash
curl -X POST http://localhost:8008/api/search/embeddings   -H 'Content-Type: application/json'   -d '{"query":"informações sobre João Neiva","top_k":10,"min_score":0.25}'
~~~

O min_score de embeddings é independente do min_score do BM25 e deve ser
calibrado experimentalmente. O modelo pode ser alterado por
EMBEDDING_MODEL_NAME; ao trocar o modelo, o índice deve ser reconstruído.

O upload pode reconstruir automaticamente o índice de embeddings depois do
NER e do BM25. Esse comportamento é controlado por
EMBEDDING_AUTO_REBUILD=true. Em instalações que preferem reconstrução manual,
defina EMBEDDING_AUTO_REBUILD=false.

### Comparação e Hybrid

A página Experimentos permite selecionar:

- NER;
- BM25;
- Hybrid;
- Embeddings.

O método Hybrid continua usando exclusivamente:

~~~text
Hybrid = α × NER + β × BM25
~~~

Embeddings é executado como uma estratégia separada e nunca entra nessa fórmula.
Assim, o experimento pode comparar Embeddings vs Hybrid vs NER vs BM25 sem
alterar a interpretação do Hybrid.

## Busca NER

```bash
curl --get http://localhost:8008/api/search/text \
  --data-urlencode 'query=João Neiva' \
  --data-urlencode 'threshold=85'
```

O resultado preserva entidades identificadas, matches, `entity_score` bruto,
explicação por entidade (similaridade, TF, IDF e peso), score NER normalizado,
rank e trecho do documento quando disponíveis.

Para reconstruir apenas o índice derivado de NER a partir de todos os textos já
persistidos em `documents.content`, sem refazer OCR nem substituir documentos:

```bash
docker compose run --rm --no-deps api \
  python3 -m scripts.rebuild_ner_index --concurrency 16 --retries 2
```

O comando limpa `entities` e `entity_mentions`, executa NER novamente para
todo o corpus e recria as menções. O `EntityScore` não é persistido por
documento: TF e IDF são calculados sobre esse índice durante cada consulta,
para sempre refletir o corpus atual.

## Busca Hybrid

A busca Hybrid executa NER e BM25 na mesma requisição e em paralelo.

O score final é:

```text
hybrid_score = α × ner_score + β × bm25_score
```

onde `α` é `ner_weight` e `β` é `bm25_weight`.

Exemplo:

```bash
curl -X POST http://localhost:8008/api/search/combined \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "prefeitura João Neiva",
    "mode": "hybrid",
    "top_k": 10,
    "min_score": 0.05,
    "ner_threshold": 85,
    "ner_weight": 0.4,
    "bm25_weight": 0.6
  }'
```

Para comparar os rankings separadamente na mesma chamada:

```bash
curl -X POST http://localhost:8008/api/search/combined \
  -H 'Content-Type: application/json' \
  -d '{"query":"João Neiva","mode":"separate","top_k":10}'
```

No modo Hybrid, a resposta pode conter score final, scores individuais, contribuições dos pesos, ranks individuais, `source`, entidades encontradas e explicação textual do cálculo.

Definir `ner_weight: 0` ou `bm25_weight: 0` permite testar a influência isolada de uma fonte mantendo o endpoint Hybrid.

## Frontend

O frontend é uma aplicação React responsiva com tema escuro padrão e alternância para tema claro.

Páginas disponíveis:

- **Dashboard**: visão geral do corpus e status dos métodos;
- **Busca**: NER, BM25, Hybrid e comparação separada;
- **Documentos**: upload real para o pipeline;
- **Indexação**: status e rebuild do índice;
- **Experimentos**: comparações entre NER, BM25, Hybrid e embeddings, sweep de pesos, métricas e exportação;
- **Sweep completo**: descoberta da melhor configuração Hybrid com BERTimbau;
- **Configurações**: status e URL da API.

A camada HTTP fica em `frontend/src/api/` e usa a variável `VITE_API_URL` durante o build. Em desenvolvimento local, o valor padrão é `http://localhost:8008`; no container de produção, o Compose usa `/backend`.

Build local:

```bash
cd frontend
npm install
npm run build
```

Desenvolvimento:

```bash
cd frontend
cp .env.example .env
npm run dev
```

## Experimentos

Na página **Experimentos**, é possível:

- executar várias consultas em um único run;
- selecionar NER, BM25, Hybrid e embeddings simultaneamente;
- configurar `top_k`, `min_score` e threshold NER;
- configurar os pesos do Hybrid;
- visualizar métricas médias, P@K, métricas por consulta e gráficos comparativos;
- executar varredura de pesos;
- exportar CSV e JSON;
- registrar os parâmetros do experimento.

Essa é a área de **comparação normal de modelos**. Todos os métodos consultam o
corpus inteiro do experimento, inclusive quando são executados juntos; assim o
ranking Hybrid não muda conforme outros modelos são marcados. Embeddings
permanece uma estratégia independente: ele não participa da fórmula Hybrid.

O botão **Sweep de pesos** nessa mesma área segue o protocolo Hybrid do Sweep
completo: fixa o corpus escolhido, `Top-K=10`, `min_score=0` e testa NER em
10%, 20%, 30%, 40% e 50% (BM25 recebe o complemento). P@1, P@3, P@5 e P@10 são
registrados, mas P@10 escolhe a configuração vencedora.

O threshold NER de busca padrão é **85**. Em **Indexação**, o campo
**Similaridade para agrupar entidades** permite definir, para cada corpus, o
limiar entre 50% e 100% usado na consolidação canônica durante a reindexação.
Esse valor é persistido com o corpus; para que a mudança tenha efeito, execute
**Reindexar NER** na base selecionada. O limiar de agrupamento e o threshold da
consulta são preservados separadamente nos relatórios de experimento.

Após executar uma comparação, use **Salvar + relatório**. O sistema arquiva a
execução em `experiments/runs/AAAA-MM-DD/HH-MM-SS/<nome>/` e gera o relatório
correspondente em `reports/AAAA-MM-DD/HH-MM-SS/<nome>/relatorio.md`. A pasta
contém configuração, métricas agregadas e por consulta, rankings, consultas,
qrels e resultados do sweep. Em **Experimentos salvos**, **Ver gráficos** abre
as métricas arquivadas sem repetir as buscas; **Importar** reativa o corpus
associado para uma nova execução.

### Sweep completo de configuração Hybrid

A página **Sweep completo** não compara métodos. Ela avalia **somente o
ranking Hybrid (NER + BM25)** para descobrir a melhor configuração. A execução
registra **P@1, P@3, P@5 e P@10**, mas a seleção usa exclusivamente a média
macro de **P@10** das consultas que tenham ao menos um qrel positivo; BM25 e
qrels usam sempre o corpus inteiro, sem restringir o
ranking a documentos que tenham menções NER.

A indexação e a extração de entidades das consultas usam sempre o modelo local
**BERTimbau LeNER-Br** (`bertimbau-lenerbr`), independentemente do provedor NER
configurado anteriormente no corpus. O sweep cruza:

- threshold NER de busca: **50% a 100%**, passo 10;
- similaridade de agrupamento na indexação: **60% a 100%**, passo 10;
- peso NER: **10% a 50%**, passo 10;
- peso BM25: complemento do NER até 100%.

São **150 configurações**. O runner reindexa o NER para cada limiar de
agrupamento, aplica novamente a indexação vencedora ao terminar e produz
`full_parameter_sweep.json`, `.csv` e `.md` com a tabela completa:

```bash
python3 -m scripts.run_full_parameter_sweep \
  --source-dir data/benchmarks/quati_entity \
  --output-dir experiments/full-parameter-sweep
```

Ao terminar, o corpus é reindexado automaticamente com a configuração
vencedora, para que a busca normal reproduza o ranking que originou o P@10
vencedor.

Para conferir uma configuração vencedora na página **Experimentos**, selecione
o mesmo corpus já reindexado, deixe apenas **Hybrid** marcado e use `Top-K=10`,
`min_score=0`, o threshold e os pesos exibidos no resultado do sweep. Nesse
modo, o Hybrid consulta o corpus inteiro e reproduz o protocolo do sweep; ao
marcar vários métodos, ele continua consultando o corpus inteiro.

Informe uma consulta por linha:

```text
João Neiva
Espírito Santo
Jan Carlos Mai Fornaciari
```

Para calcular métricas de Information Retrieval, informe julgamentos de relevância no formato:

```text
João Neiva || 18952-2015,documento-02
Espírito Santo || documento-03
```

O sistema calcula, por método e consulta:

```text
Precision = documentos relevantes recuperados / documentos recuperados
Recall    = documentos relevantes recuperados / documentos relevantes existentes
F1        = média harmônica entre Precision e Recall
```

### Benchmark jurídico-documental

O repositório inclui um benchmark sintético em
`experiments/datasets/legal_retrieval_benchmark.json`. Ele contém 30 textos
jurídicos/administrativos em português, com menções anotadas de pessoas e
locais, além de 24 consultas com os documentos relevantes esperados. O conjunto
mistura consultas com pessoa e local (NER), correspondência lexical (BM25),
paráfrases de temas jurídicos (embeddings) e negativos difíceis que compartilham
local ou vocabulário, mas não são relevantes. Três consultas possuem mais de um
documento relevante.

O dataset é sintético e serve para validar o pipeline; ele não representa
orientação jurídica nem um corpus oficial.

Importe o benchmark pelo endpoint abaixo ou execute a indexação manualmente no
serviço da API. A operação insere os textos no corpus, cria as menções de
entidades, reconstrói o BM25 e atualiza embeddings antes de disponibilizar as
consultas e os julgamentos no catálogo de corpora:

```bash
curl -X POST http://localhost:8008/api/experiments/dataset/import \
  -H 'Content-Type: application/json' \
  -d '{"rebuild_embeddings":true}'
```

Alternativamente:

```bash
docker compose exec api \
  python3 scripts/import_experiment_dataset.py
```

Depois, reconstrua o índice de embeddings pela página **Indexação**. Para fazer
isso durante a importação, use `--rebuild-embeddings`; essa opção pode carregar
o modelo semântico e consumir mais tempo/memória. O benchmark também fica
disponível em `GET /api/experiments/dataset`.

### Importar corpus externo para experimentos

Um corpus externo preparado pode ser importado para o banco PostgreSQL da API.
O primeiro corpus disponível é o **Ulysses-RFCorpus**, formado por proposições
legislativas e julgamentos de relevance feedback. Após chamar o endpoint de
importação, ele aparece em **Experimentos → Corpus indexado** para ativação e
execução das comparações. Na primeira importação, o sistema:

1. cria um corpus isolado no PostgreSQL, preservando os corpora já importados;
2. na primeira importação, executa NER e grava `entities` e `entity_mentions`;
3. na primeira importação, constrói BM25 e embeddings sobre os mesmos textos;
4. nas importações seguintes, apenas ativa os índices já persistidos;
5. carrega as consultas e os qrels no painel para que NER, BM25, Hybrid e
   embeddings sejam comparados com o mesmo protocolo.

O corpus preparado contém 8.570 documentos, 692 consultas e 9.878 qrels. Cada
documento e entidade recebe um `corpus_id`; os artefatos ficam em
`data/bm25/<corpus_id>/` e `data/embeddings/<corpus_id>/`. Assim, BM25, IDF,
embeddings e entidades representam sempre a mesma versão do corpus, sem
misturar documentos de experimentos distintos.

Também é possível consultar os corpora disponíveis e ativá-los pela API:

```bash
curl http://localhost:8008/api/experiments/corpora
curl -X POST http://localhost:8008/api/experiments/corpora/ulysses_rf/import
curl http://localhost:8008/api/experiments/collections
curl -X POST http://localhost:8008/api/experiments/corpora/ulysses_rf/activate
curl -X POST http://localhost:8008/api/experiments/corpora/ulysses_rf/reindex
```

`activate` troca somente o corpus ativo, sem reindexar. `reindex` é explícito
e recria NER, BM25 e embeddings apenas para o corpus indicado. Na interface,
as mesmas ações ficam em **Experimentos → Corpus persistido no banco**.

### Precision@K

A métrica principal da comparação é calculada no topo do ranking:

```text
Precision@K = documentos relevantes entre os K primeiros / K
```

Se um método retornar menos de K documentos por causa de `min_score` ou de um
threshold, as posições ausentes contam como erros. Isso mantém a comparação
justa entre NER, BM25, Hybrid e embeddings. A interface mostra também
Recall@K e F1@K e exporta os valores no CSV/JSON do experimento.

O cálculo determinístico usado pelo backend está em
`app/services/evaluation_service.py` e possui testes unitários próprios.

Sem ground truth, a interface mostra `—` para as métricas e mantém apenas os scores reais retornados pelos métodos. Isso evita apresentar métricas artificiais.


### Arquivamento por data

Os resultados de cada execução são separados pela data do experimento:

```text
experiments/runs/AAAA-MM-DD/
reports/AAAA-MM-DD/
```

Os arquivos brutos, tabelas e varreduras ficam em `experiments/runs/`. O
relatório interpretativo fica em `reports/`. Para preparar as pastas de uma
nova execução:

```bash
python3 scripts/create_experiment_run.py
```

O benchmark executado em 21/09/2026 está documentado em
`reports/2026-09-21/relatorio.md` e seus artefatos estão em
`experiments/runs/2026-09-21/`.

## Testes

Os testes do backend devem ser executados dentro do container:

```bash
docker compose build api
docker compose run --rm --no-deps api \
  python3 -m unittest discover -s tests -v
```

O frontend pode ser validado pelo build Docker:

```bash
docker compose build frontend
```

Verificação rápida:

```bash
curl http://localhost:8008/
curl http://localhost:5173/health
```

## Limpar o ambiente

### Limpar apenas o índice BM25

```bash
docker compose exec api rm -rf /app/data/bm25/*
curl -X POST http://localhost:8008/api/search/bm25/rebuild
```

### Resetar completamente o banco e o corpus local

Este procedimento remove documentos, entidades, menções, arquivos OCR e o volume PostgreSQL:

```bash
docker compose down -v

find data/documents -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
find data/ocr -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
find data/bm25 -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +

docker compose up -d --build
```

## Troubleshooting

### Frontend mostra API offline

```bash
docker compose ps
curl http://localhost:5173/backend/
curl http://localhost:8008/
```

Depois faça um hard refresh no navegador (`Ctrl + Shift + R`).

### Upload retorna HTTP 413

O Nginx do frontend aceita até 100 MB. Confirme se a imagem atual foi reconstruída:

```bash
docker compose build frontend
docker compose up -d frontend
```

### API ainda está iniciando

O modelo NER local é baixado e carregado no primeiro uso:

```bash
docker compose logs -f api
```

### Container órfão no Compose

```bash
docker compose down --remove-orphans
docker compose up -d --build
```

## Limitações atuais

- a lista persistida de documentos ainda não possui uma rota dedicada no backend;
- os julgamentos de relevância são informados manualmente no frontend;
- a reconstrução do BM25 é completa após alterações no corpus;
- a estratégia Hybrid é uma fusão linear explicável, não um modelo de embeddings;
- o modelo BERTimbau LeNER-Br é especializado em texto jurídico brasileiro;
- o OCR remoto recebe PDFs; imagens suportadas são convertidas localmente para
  PDF antes do envio, sem alterar o texto contínuo armazenado no corpus.

## Próximos experimentos

- persistir conjuntos de consultas e julgamentos de relevância;
- adicionar Precision@K, Recall@K, F1@K, MAP, MRR e nDCG;
- comparar múltiplos corpora e versões do OCR;
- avaliar stemming e lematização como condições experimentais separadas;
- adicionar busca semântica por embeddings mantendo a mesma interface de avaliação;
- estudar atualização incremental ou índices externos para corpora maiores.

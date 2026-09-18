# BertIndex Frontend

Frontend React + TypeScript + Vite para o laboratório de Recuperação de
Informação do BertIndex.

## Desenvolvimento

~~~bash
cp .env.example .env
npm install
npm run dev
~~~

Abra http://localhost:5173.

VITE_API_URL define o backend. O valor padrão é http://localhost:8008. A API
FastAPI precisa estar em execução e aceitar a origem do frontend por meio de
CORS_ORIGINS.

## Docker Compose

Para subir PostgreSQL, API e frontend juntos:

~~~bash
docker compose up -d --build
~~~

O frontend é compilado em uma imagem Node e servido em produção pelo Nginx:

- aplicação: http://localhost:5173;
- health check: http://localhost:5173/health;
- API: http://localhost:8008;
- documentação da API: http://localhost:8008/docs.

O proxy do frontend aceita arquivos de até 100 MB e mantém timeout ampliado
para que OCR, NER e TF-IDF possam terminar durante o upload.

No build Docker, `VITE_API_URL` usa `/backend`. O Nginx encaminha esse caminho
internamente para o serviço `api`, mantendo a comunicação do navegador no
mesmo endereço do frontend. Isso evita problemas de CORS e de resolução de
`localhost` quando a interface é acessada por outro computador.

Para apontar o bundle para uma URL externa da API, execute:

~~~bash
VITE_API_URL=http://localhost:8008 docker compose up -d --build frontend
~~~

Logs e encerramento:

~~~bash
docker compose logs -f frontend
docker compose down
~~~

## Build

~~~bash
npm run build
npm run preview
~~~

## Integração

A camada HTTP está em src/api/ e não é chamada diretamente pelos componentes.
Os contratos disponíveis usam os endpoints existentes:

- GET /api/search/text;
- POST /api/search/tfidf;
- POST /api/search/combined;
- POST /api/search/tfidf/rebuild;
- POST /api/documents/index.
- GET /api/documents?limit=100&offset=0.

O endpoint de listagem consulta os documentos persistidos no PostgreSQL e a
página Documentos atualiza a tabela após cada upload. Um endpoint de ground
truth ainda não é exposto pelo backend atual. A página Experimentos executa comparações reais
orquestrando os endpoints de busca existentes, permite várias consultas por
execução, varredura de pesos Hybrid e exportação CSV/JSON. Precision, Recall e
F1 só são calculados quando o pesquisador informa julgamentos no formato:

~~~text
João Neiva || 18952-2015,documento-02
Espírito Santo || documento-03
~~~


## Embeddings nos experimentos

A busca semântica é uma estratégia independente. O frontend usa:

- POST /api/search/embeddings;
- POST /api/search/embeddings/rebuild;
- GET /api/search/embeddings/status.

Na página Experimentos, Embeddings pode ser selecionado ao lado de NER, TF-IDF
e Hybrid. O Hybrid permanece restrito à fusão NER + TF-IDF. O sweep de pesos
também varia somente os pesos de NER e TF-IDF, sem incluir embeddings.

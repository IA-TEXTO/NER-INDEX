FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/app/data/huggingface

# Dependências do sistema
RUN apt-get update && apt-get install -y \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependências Python
COPY requirements.txt .

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.1+cu128 && \
    python3 -m pip install -r requirements.txt

# Código da aplicação
COPY app ./app
COPY tests ./tests
COPY experiments ./experiments
COPY reports ./reports
COPY scripts ./scripts

# Diretórios utilizados pelo indexador
RUN mkdir -p \
    /app/data/documents \
    /app/data/ocr \
    /app/data/huggingface \
    /app/data/bm25 \
    /app/data/embeddings

# Porta da API
EXPOSE 8000

# Inicia o FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

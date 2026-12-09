FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies and package
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY data/corpus ./data/corpus
COPY data/eval ./data/eval
COPY reports/baseline_ablation.json ./reports/baseline_ablation.json

RUN pip install --upgrade pip && pip install .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "hybrid_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

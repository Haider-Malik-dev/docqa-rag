FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models \
    DOCQA_INDEX_DIR=/data/index \
    DOCQA_DOCS_ROOT=/data/docs

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# Fetch the embedding model at build time so the container starts without
# needing to reach Hugging Face.
RUN python -c "from docqa.config import DEFAULT_EMBED_MODEL; \
from docqa.embeddings import FastEmbedEmbedder; \
FastEmbedEmbedder(DEFAULT_EMBED_MODEL).embed_query('warm up')"

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data/docs /data/index \
    && chown -R app /data /models
USER app

EXPOSE 8000
CMD ["uvicorn", "docqa.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/hf
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-retrieval.txt requirements-api.txt ./
RUN pip install -r requirements-retrieval.txt -r requirements-api.txt pillow

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /hf /app/vector_db/status /app/storage/cache/thumbs /app/captions \
 && chown -R app:app /hf /app
COPY --chown=app:app api/ api/
COPY --chown=app:app retrieval/ retrieval/
COPY --chown=app:app config/ config/
COPY --chown=app:app --from=web /web/dist web/dist

USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

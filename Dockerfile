FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN useradd --create-home --uid 10001 rag
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY eval ./eval
RUN mkdir -p /app/data && chown -R rag:rag /app
USER rag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "rag.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

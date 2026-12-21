FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . \
 && pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
# The large spaCy model is part of the image: the service never downloads anything at start-up (ADR 011).
# Trained artifacts are mounted at runtime: -v $(pwd)/artifacts:/app/artifacts
ENV CI_ARTIFACTS_DIR=/app/artifacts CI_AUDIT_DB=/app/artifacts/audit.sqlite
RUN useradd --create-home appuser && mkdir -p /app/artifacts && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "complaint_intel.service.app:app", "--host", "0.0.0.0", "--port", "8000"]

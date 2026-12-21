FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[dashboard]"
# The dashboard (same image, different command in docker-compose.yml): app code and its theme.
COPY app ./app
COPY .streamlit ./.streamlit
# Trained artifacts are mounted at runtime: -v $(pwd)/artifacts:/app/artifacts
ENV CI_ARTIFACTS_DIR=/app/artifacts CI_AUDIT_DB=/app/artifacts/audit.sqlite
RUN useradd --create-home appuser && mkdir -p /app/artifacts && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "complaint_intel.service.app:app", "--host", "0.0.0.0", "--port", "8000"]

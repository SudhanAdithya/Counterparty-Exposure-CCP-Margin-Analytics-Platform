FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CCR_RUNS_DIR=/app/runs
COPY pyproject.toml README.md ./
COPY ccr ./ccr
COPY data ./data
COPY scripts ./scripts
RUN pip install --no-cache-dir .
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ccr.service.api:app", "--host", "0.0.0.0", "--port", "8000"]

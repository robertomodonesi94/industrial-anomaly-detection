# Inference image: onnxruntime on CPU, no torch. The models (ONNX INT8 + manifest.json) are copied from models/,
# produced by `python -m iad export`; without them the API starts and /health lists no categories.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 IAD_MODEL_DIR=/app/models
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" && useradd --create-home app
COPY models/ ./models/
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "iad.api:app", "--host", "0.0.0.0", "--port", "8000"]

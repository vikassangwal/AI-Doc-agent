FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Copy project metadata, source code, and sample documents
COPY pyproject.toml README.md LICENSE ATTRIBUTION.md ./
COPY docforge ./docforge
COPY samples ./samples

# Install DocForge AI with its lightweight core dependencies
# To bundle optional engines (e.g. docling, pymupdf), override with:
#   pip install --no-cache-dir ".[docling]"
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "docforge.api.server:app", "--host", "0.0.0.0", "--port", "8000"]

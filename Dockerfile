# Production Cloud Container for StockPred / QuantDesk (Paper & Research Mode Only)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install minimal runtime dependencies (libgomp1 for PyTorch/scikit-learn CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first, then remaining requirements
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy application source, precomputed checkpoints, caches, and CSV data
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY run_server.py download_universe.py ./

# Create non-root runtime user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=5)"

CMD ["sh", "-c", "uvicorn src.dashboard.api:app --host 0.0.0.0 --port ${PORT:-8000}"]

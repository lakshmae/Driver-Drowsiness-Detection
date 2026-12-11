# DriverGuard AI - Production Docker Image (CPU, Linux)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/tmp \
    PORT=8501

WORKDIR /app

# System libraries required by OpenCV headless, PyAV, WebRTC, and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid multi-GB CUDA packages in CPU containers
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-docker.txt ./
RUN pip install -r requirements-docker.txt

# Copy application code and pre-generated metadata/reports
COPY app.py main.py config.py ./
COPY .streamlit/ ./.streamlit/
COPY pages/ ./pages/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY reports/ ./reports/
COPY models/ ./models/

# Ensure runtime directories exist, are writable by non-root HF Spaces user, and download yolov8n-pose.pt
RUN mkdir -p /app/logs /app/data/raw/dms /app/.keras_cache /app/.ultralytics_cache && \
    python scripts/download_models.py && \
    chmod -R 777 /app/logs /app/models /app/data /app/.keras_cache /app/.ultralytics_cache

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT}/_stcore/health || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]

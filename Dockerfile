# ============================================================
# Dockerfile
#
# WHY DOCKER:
# "Works on my machine" is not acceptable in production.
# Docker packages your app + all dependencies + runtime
# into a single, reproducible image that runs identically
# everywhere: your laptop, CI/CD, staging, production.
#
# BUILD:
#   docker build -t credit-risk-api .
#
# RUN:
#   docker run -p 8000:8000 credit-risk-api
# ============================================================

# Use Python 3.10 slim for smaller image size
# slim = no dev tools, smaller attack surface
FROM python:3.10-slim

# Metadata (shows in docker inspect)
LABEL maintainer="your-email@example.com"
LABEL description="Credit Risk Prediction API"
LABEL version="1.0.0"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1   \
    PYTHONUNBUFFERED=1          \
    PYTHONPATH=/app             \
    PORT=8000

# Create non-root user for security
# WHY: Running as root inside containers is a security risk
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set working directory
WORKDIR /app

# Install system dependencies
# WHY SEPARATE: This layer is cached unless requirements change
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*   # clean up to reduce image size

# Install Python dependencies
# WHY COPY REQUIREMENTS FIRST: Docker layer caching means if
# requirements.txt doesn't change, this expensive step is cached
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/

# Copy trained model artifacts
# In production, you'd mount these via Docker volumes
COPY models/ ./models/

# Create directories for reports/data
RUN mkdir -p data/raw data/processed data/reference reports models

# Change ownership to non-root user
RUN chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check — Docker will mark container as unhealthy if this fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1

# Start the API server
# WHY GUNICORN + UVICORN: Gunicorn manages multiple workers,
# Uvicorn provides async capability. Together they handle
# production load better than uvicorn alone.
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]

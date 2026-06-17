# omega-demo: authoritative example workload for the Omega AI HPC runnable demo.
# Small, deterministic, GPU-free numerical job. See README.md.
FROM python:3.12-slim

# Predictable Python runtime: no .pyc files, unbuffered stdout so the job
# summary streams immediately, and no implicit pip version checks.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OCI provenance labels so GHCR links the package back to its source repo.
LABEL org.opencontainers.image.source="https://github.com/Omega-AI-HPC/omega-demo" \
      org.opencontainers.image.description="Deterministic numerical example workload for the Omega AI HPC runnable demo (F09)." \
      org.opencontainers.image.licenses="MIT"

WORKDIR /app

# Install pinned dependencies first so the layer caches independently of source.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source.
COPY main.py ./

# Default to running the deterministic job.
CMD ["python", "main.py"]

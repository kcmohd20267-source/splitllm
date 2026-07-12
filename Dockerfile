# Multi-stage Dockerfile for SplitLLM — small final image, fast rebuilds.

# ---- builder stage -----------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build deps for numpy / scikit-learn (when present).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

# Copy only pyproject first for better layer caching.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# Install the package with all extras into a virtualenv we can copy later.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[all]"

# ---- runtime stage -----------------------------------------------------------
FROM python:3.11-slim AS runtime

# Minimal runtime deps: curl for healthchecks, no build tools.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl && \
    rm -rf /var/lib/apt/lists/*

# Copy the venv from builder.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Copy the source (for dashboard.py which streamlit loads by path).
COPY --from=builder /app/src /app/src
WORKDIR /app

# Default config — LOCAL FIRST strategy (0 Fireworks tokens)
ENV SPLITLLM_LOG_LEVEL=INFO
ENV SPLITLLM_LOCAL_URL=http://localhost:11434
ENV SPLITLLM_LOCAL_MODEL=llama3:128b
# Complexity threshold=1.0 means ALL queries stay local (0 Fireworks tokens)
# Fireworks is ONLY used as emergency fallback if local model fails

# Create input/output dirs for hackathon eval harness
RUN mkdir -p /input /output

# Default: run the hackathon evaluation harness.
# The AMD hackathon runs: docker run -v /input -v /output -e FIREWORKS_API_KEY ...
# This reads queries from /input/*.json and writes /output/results.json
CMD ["splitllm", "eval-run", "--input", "/input", "--output", "/output"]

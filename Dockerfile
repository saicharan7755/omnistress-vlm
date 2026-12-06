# syntax=docker/dockerfile:1.7
# ============================================================================
# OmniStress-VLM — multi-stage image
#   stage 1 (builder):  compile Pillow / Matplotlib / Cairo dependencies
#   stage 2 (runtime):  slim runtime + fonts + the virtualenv, port 8501
# ============================================================================

# ---------------------------------------------------------------- stage 1 ---
FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# System libraries required to *build* Pillow, Matplotlib and Cairo bindings:
#   libjpeg/zlib/libtiff/libwebp/lcms2  -> Pillow codecs
#   libfreetype/harfbuzz/fribidi        -> Matplotlib text rendering
#   libcairo2-dev + pkg-config          -> Cairo (pycairo / cairocffi)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        python3-dev \
        libjpeg-dev \
        zlib1g-dev \
        libtiff-dev \
        libwebp-dev \
        liblcms2-dev \
        libfreetype6-dev \
        libharfbuzz-dev \
        libfribidi-dev \
        libopenjp2-7-dev \
        libcairo2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip && pip install -r requirements.txt

# ---------------------------------------------------------------- stage 2 ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Runtime shared libraries + fonts.
# fonts-dejavu-core is REQUIRED: the generators load
# /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf for ground-truth text.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg62-turbo \
        zlib1g \
        libtiff6 \
        libwebp7 \
        liblcms2-2 \
        libfreetype6 \
        libharfbuzz0b \
        libfribidi0 \
        libopenjp2-7 \
        libcairo2 \
        fonts-dejavu-core \
        fonts-liberation \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY . .

# Don't ship junk into the image
RUN rm -rf .git node_modules .next __pycache__ tests/__pycache__ \
           generators/__pycache__ evaluator/__pycache__ \
           stress_layer/__pycache__ fuzzer/__pycache__ utils/__pycache__ \
           2>/dev/null || true

# Pre-bake offline demo data inside the image so `docker run` works
# with zero network and zero API keys.
RUN python scripts/seed_demo_data.py --quiet || true

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

# API keys arrive via `env_file: .env` in docker-compose (or -e flags)
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

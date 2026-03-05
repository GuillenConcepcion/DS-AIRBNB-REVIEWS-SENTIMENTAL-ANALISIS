# ─────────────────────────────────────────────────────────────────────────────
# Airbnb NYC 2019 — Sentiment Analysis Dashboard
# Build : docker build -t airbnb-sentiment .
# Run   : docker run -p 8501:8501 airbnb-sentiment
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# System dependencies for scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer cache-friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data required by the pipeline & dashboard
RUN python -c "\
    import nltk; \
    [nltk.download(pkg, quiet=True) for pkg in \
    ['vader_lexicon','stopwords','wordnet','punkt','omw-1.4']]"

# Copy project files
COPY run_pipeline.py ./run_pipeline.py
COPY ["AirBnb reviews Sentimental Analysis", "./AirBnb reviews Sentimental Analysis/"]

# ── Entrypoint ────────────────────────────────────────────────────────────────
# 1. If the cleaned dataset doesn't exist, run the full pipeline first.
# 2. Launch the Streamlit dashboard.
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["sh", "-c", "\
    CLEANED='AirBnb reviews Sentimental Analysis/Dataset/Cleaned Data/reviews_cleaned.csv'; \
    if [ ! -f \"$CLEANED\" ]; then \
    echo '==> Running preprocessing + ML pipeline...'; \
    python run_pipeline.py; \
    fi; \
    echo '==> Starting Streamlit dashboard...'; \
    streamlit run 'AirBnb reviews Sentimental Analysis/dashboard.py' \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    "]

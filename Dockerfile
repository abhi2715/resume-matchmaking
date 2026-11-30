# Portable container for hosts like Hugging Face Spaces, Railway or Fly.io.
# (Streamlit Community Cloud doesn't need this — it reads requirements.txt directly.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first analysis is fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && chmod -R a+rX /app/.cache

COPY . .

EXPOSE 8501
# OPENAI_API_KEY is supplied by the host's secrets/env settings — never baked in.
CMD streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true

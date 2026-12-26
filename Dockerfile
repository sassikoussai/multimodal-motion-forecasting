# ── Stage 1 : Builder (installation des dépendances figées) ────────────────
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements-serving.txt .

# PyTorch CPU-only pour garder l'image légère
RUN pip install --no-cache-dir --prefix=/install \
    torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --prefix=/install -r requirements-serving.txt

# ── Stage 2 : Runtime (image minimale, utilisateur non-root) ────────────────
FROM python:3.12-slim AS runtime

RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser data/processed/norm.json ./data/processed/norm.json
COPY --chown=appuser:appuser reports/final_selection.json ./reports/final_selection.json

USER appuser
ENV PYTHONPATH=/app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

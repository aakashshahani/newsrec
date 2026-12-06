# Serving image for the NewsRec API. Uses the slim serving deps (no torch): item vectors
# are precomputed into artifacts/ at training time, so the container only needs numpy+faiss
# to retrieve. Build trained artifacts first (scripts/train_two_tower.py), then mount or
# copy artifacts/ into the container.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY config.yaml .

# run as an unprivileged user: the server only reads its code and the mounted artifacts
RUN useradd --create-home --uid 10001 newsrec
USER newsrec

# artifacts/ (model bundle + FAISS index + processed data) are provided at run time,
# usually via a bind mount in docker-compose, so they are not baked into the image.
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "newsrec.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

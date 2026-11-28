FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Bake demo weights into the image; mount a volume over /data/weights to
# supply real ones.
RUN python -I scripts/generate_weights.py --out /data/weights \
    && useradd --system --uid 10001 appuser \
    && chown -R appuser /data

USER appuser

ENV MODEL_DIR=/data/weights \
    MEMORY_LIMIT_BYTES=67108864

EXPOSE 8000

# Single process on purpose: the memory ledger is per-process.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

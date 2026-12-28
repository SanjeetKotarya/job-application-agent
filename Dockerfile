FROM python:3.10-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=-1 \
    HF_HOME=/model-cache \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch \
    && python -m pip install --no-cache-dir -r requirements.txt
RUN python -c "import faiss, sentence_transformers, torch; assert torch.version.cuda is None, 'Expected CPU-only PyTorch'; print('CPU PyTorch', torch.__version__, '| Sentence Transformers', sentence_transformers.__version__, '| FAISS', faiss.__version__)"

COPY job_agent/ ./job_agent/
COPY web.py ./web.py
COPY web/ ./web/

RUN groupadd --system app \
    && useradd --system --gid app --create-home --home-dir /home/app app \
    && mkdir -p /app/.cache /model-cache \
    && chown -R app:app /app/.cache /model-cache

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]

CMD ["uvicorn", "web:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM runtime AS test

USER root
COPY requirements-dev.txt ./
RUN python -m pip install --timeout 100 --no-cache-dir -r requirements-dev.txt
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/
RUN chown -R app:app /app/benchmarks /app/tests
USER app
RUN python -m pytest -q -p no:cacheprovider

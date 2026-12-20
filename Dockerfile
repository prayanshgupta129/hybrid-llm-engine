FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HLE_MOCK=0 \
    HLE_DEVICE=auto

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Default: serve the FastAPI SSE backend. Override command for benchmarks:
#   docker run --gpus all hle python benchmarks/run_bench.py --device cuda
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]

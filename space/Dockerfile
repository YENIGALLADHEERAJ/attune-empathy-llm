FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only PyTorch keeps the image small; the Space has no GPU.
COPY requirements-space.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-space.txt

COPY --chown=user . /app
USER user

ENV HF_HOME=/home/user/.cache/huggingface \
    PYTHONPATH=/app/src \
    EMO_DEVICE=cpu \
    EMO_ADAPTER=/app/adapter \
    EMO_PRELOAD=1 \
    EMO_TRUST_PROXY=1 \
    EMO_WEB_DIR=/app/web \
    HF_HUB_DISABLE_TELEMETRY=1

# Bake the base model into the image so a cold start only has to load it, not download 6 GB.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct', allow_patterns=['*.json','*.safetensors','*.txt','merges.txt'])"

EXPOSE 7860
CMD ["uvicorn", "emo.server:app", "--host", "0.0.0.0", "--port", "7860"]

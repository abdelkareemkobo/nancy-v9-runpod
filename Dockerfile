# Minimal slim audio-only image for Nancy v9 on RunPod Load-Balancing Serverless.
# ~3 GB compressed vs ~25 GB vLLM images. Zero runtime pip installs.
# Supports Ampere (RTX A4000 / A100), Ada (L4 / RTX 4090), Hopper (H100), and Blackwell (RTX 5090).
FROM python:3.12.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4 \
    PORT=8000 \
    PORT_HEALTH=8000 \
    NANCY_REQUIRE_CUDA=1 \
    NANCY_REQUIRE_AUTH=1 \
    NANCY_REQUIRE_PINNED_REV=1 \
    NANCY_EXIT_ON_UNHEALTHY=1 \
    NANCY_MAX_BATCH=16

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app

# 1) PyTorch CUDA 12.8 runtime (bundles cu128 + cuDNN; zero base CUDA image bloat)
RUN uv pip install --system --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.9.1

# 2) Exact pinned minimal audio + HTTP runtime dependencies
#    - Install transformers from pinned official commit with native cohere_asr_v2
#    - Install julius with --no-deps so it never overwrites torch+cu128
RUN uv pip install --system --no-cache \
      "https://github.com/huggingface/transformers/archive/c7965fa96761e91b547751dadd3c65fb6d50dbb3.tar.gz" \
      hf-xet==1.8.2 \
      huggingface-hub==2.9.0 \
      numpy==2.6.0 \
      sentencepiece==0.2.3 \
      protobuf==7.37.1 \
      safetensors==0.8.0 \
      tokenizers==0.23.3 \
      fastapi==0.115.12 \
      uvicorn==0.34.2 \
 && uv pip install --system --no-cache --no-deps \
      julius==0.2.8

# 3) Build-time import & feature-extractor smoke check (fails fast if anything is missing)
RUN python3 -c "import torch, numpy, julius, fastapi, uvicorn, sentencepiece, safetensors, tokenizers, huggingface_hub; \
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor; \
from transformers.models.cohere_asr_v2 import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor; \
from transformers.models.cohere_asr import CohereAsrFeatureExtractor; \
fe = CohereAsrFeatureExtractor(); \
out = fe([numpy.zeros(16000, dtype=numpy.float32)], sampling_rate=16000, return_tensors='pt'); \
print('SLIM_IMAGE_SMOKE_OK', torch.__version__, tuple(out['input_features'].shape))"

COPY server.py /app/server.py

RUN python3 -c "import py_compile; py_compile.compile('/app/server.py', doraise=True)"

EXPOSE 8000

CMD ["python3", "-u", "/app/server.py"]

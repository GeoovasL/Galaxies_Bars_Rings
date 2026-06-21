# Multi-stage image for RingGalaxiesAnalysis.
#
# Common Python dependencies live in requirements.txt; only the torch build
# differs between CPU and GPU. Choose the target at build time:
#
#   CPU  (runs anywhere):
#     docker build --target cpu -t ringgalaxies:cpu .
#   GPU  (needs NVIDIA driver + Container Toolkit, run with --gpus all):
#     docker build --target gpu -t ringgalaxies:gpu .
#
# Python and torch are pinned to the versions of the verified training env
# (Python 3.14, torch 2.12.0, CUDA 13.0). torch is installed BEFORE
# requirements.txt so timm picks up the pinned build instead of pulling a
# generic torch wheel from PyPI.

FROM python:3.14-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf

WORKDIR /app

# git is used by the prediction registry to stamp the model version (commit SHA).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip

COPY requirements.txt .

# --- CPU target: torch without CUDA, runs on any machine ---
FROM base AS cpu
RUN pip install torch==2.12.0 torchvision==0.27.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt
COPY . .
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# --- GPU target: torch with CUDA 13.0 (driver provided by host, --gpus all) ---
FROM base AS gpu
RUN pip install torch==2.12.0 torchvision==0.27.0 \
        --index-url https://download.pytorch.org/whl/cu130 \
    && pip install -r requirements.txt
COPY . .
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

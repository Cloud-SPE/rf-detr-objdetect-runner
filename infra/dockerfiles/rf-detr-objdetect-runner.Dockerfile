# rf-detr-objdetect-runner — RF-DETR detection on CUDA 13.
# Build context: repo root.

ARG REGISTRY=tztcloud
ARG LOCAL_REGISTRY=local
ARG TAG=v0.1.0
ARG BASE_IMAGE=${LOCAL_REGISTRY}/cuda13-python-base:${TAG}
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

FROM ${BASE_IMAGE} AS builder

# Build deps live only in the builder stage; runtime stage doesn't FROM builder
# so build-essential never ships in the final image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ARG PYTORCH_INDEX_URL
RUN uv pip install --no-cache torch torchvision --index-url ${PYTORCH_INDEX_URL}

WORKDIR /build
COPY rf-detr-objdetect-runner/pyproject.toml ./
COPY rf-detr-objdetect-runner/src ./src
RUN uv pip install --no-cache \
        "fastapi>=0.115.0,<0.117.0" \
        "pydantic>=2.9.0,<3.0.0" \
        "pydantic-settings>=2.5.0,<3.0.0" \
        "uvicorn[standard]>=0.30.0,<0.33.0" \
        "prometheus-client>=0.21.0,<0.22.0" \
        "python-multipart>=0.0.12,<0.1.0" \
    && uv pip install --no-cache .

# Slim the venv before it's copied into the runtime stage. Only what's verified
# safe to remove without breaking `import torch` (~0.6 GB off the venv):
#   - triton  : torch.compile JIT (runner defaults INFERENCE_COMPILE=false)
#   - bytecode caches, torch's bundled test suite, static archives (.a)
# IMPORTANT: the bundled CUDA libs under nvidia/* CANNOT be removed — torch's
# cu128 build hard-links them at import. Verified on GPU that deleting any of
# nvidia/cusparselt, nvidia/nccl, or nvidia/nvshmem breaks `import torch`
# (libcusparseLt / libnccl / libnvshmem_host ImportError). So all of
# cublas/cudnn/cusparse/cusparselt/nccl/nvshmem/cusolver/cufft/curand/... stay.
# Verified on GPU after this prune: torch CUDA matmul + RFDETRNano.predict() work.
RUN SP="$(python -c 'import site; print(site.getsitepackages()[0])')" \
    && rm -rf "$SP"/triton \
    && find "$SP" -depth -type d -name "__pycache__" -exec rm -rf {} + \
    && find "$SP" -depth -type d -name tests -path "*/torch/*" -exec rm -rf {} + \
    && find "$SP" -name "*.a" -delete

FROM ${BASE_IMAGE} AS runtime

# Apache-2.0: provenance labels. Apache imposes no network-use source-offer; the
# source label simply records where this image came from.
LABEL org.opencontainers.image.source="https://github.com/Cloud-SPE/livepeer-modules-object-detection-rf-detr-runner"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.title="rf-detr-objdetect-runner"
LABEL org.opencontainers.image.description="RF-DETR object-detection runner (POST /v1/detections)"

# Runtime media deps for video decoding + headless OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder --chown=runner:runner /opt/venv /opt/venv
COPY --chown=runner:runner infra/offerings/rf-detr-objdetect-runner.yaml /etc/runner/offering.yaml

RUN mkdir -p /models /tmp/object-detection \
    && chown -R runner:runner /models /tmp/object-detection /etc/runner

VOLUME /models

ENV CAPABILITY_NAME=object-detection \
    MODEL_ID=rf-detr-nano \
    MODEL_DIR=/models \
    RF_HOME=/models \
    RUNNER_PORT=8080 \
    DEVICE=cuda \
    MAX_QUEUE_SIZE=5 \
    DEFAULT_CONF=0.5 \
    DEFAULT_IMAGE_SIZE=0 \
    MAX_DETECTIONS=300 \
    MAX_VIDEO_FRAMES=1800 \
    OPTIMIZE_FOR_INFERENCE=true \
    INFERENCE_COMPILE=false \
    INFERENCE_DTYPE=float32 \
    TMP_DIR=/tmp/object-detection \
    METRICS_ENABLED=false \
    SOURCE_URL=https://github.com/Cloud-SPE/livepeer-modules-object-detection-rf-detr-runner

USER runner

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')" || exit 1

CMD ["python", "-m", "rf_detr_objdetect_runner"]

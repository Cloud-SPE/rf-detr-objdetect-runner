# PLANS

Forward-looking work. Active items at the top; completed items get a strikethrough
or move to [`CHANGELOG.md`](./CHANGELOG.md).

## Active

- **Shrink the runner image further.** Pruned ~0.6 GB (triton + caches + torch
  tests) in the builder stage — GPU-verified safe. The bundled CUDA libs
  (cublas/cudnn/cusparse/cusparselt/nccl/nvshmem/...) CANNOT be removed: torch
  hard-links them at import (verified — deleting cusparselt, nccl, or nvshmem each
  breaks `import torch`).
  The only real lever left is basing on a smaller image than
  `nvidia/cuda:13.2.1-runtime` since the torch wheel ships its own CUDA userspace
  — but that would diverge from the shared base (see
  [`SHARED-BASE-IMAGES.md`](./SHARED-BASE-IMAGES.md)), so it needs a deliberate
  decision across the sibling repos.
- **End-to-end smoke against a running broker.** The runner itself is GPU-smoke
  verified (see [`QUALITY_SCORE.md`](./QUALITY_SCORE.md)); wiring it behind an
  actual capability broker is not yet exercised.
- **Track upstream `rfdetr` releases.** Pinned to `rfdetr==1.7.1`. Bump
  deliberately and re-run the GPU smoke when a new release lands.
- **Verify the cu128-on-CUDA13 + `rfdetr`/`transformers`/`torch` matrix** on the
  target GPU. RF-DETR loads a DINOv2 backbone via `transformers`; confirm the
  pinned versions resolve and run.
- **Batched video inference.** Frames are scored one-by-one today. RF-DETR
  `predict()` accepts a list of images — batching N frames per call should lift
  video throughput. Also consider a frame-stride option for long videos.
- **Bump PyTorch wheel index to `cu130` once published.** Currently using
  `cu128` (latest CUDA 12.x wheels) on the CUDA 13 base via forward-compat.
  One-line change to `PYTORCH_INDEX_URL` in [`build-images.sh`](./build-images.sh).
- **GPU smoke gate.** CI doesn't run GPU smoke (no GPUs on GitHub-hosted
  runners). Decide whether to add a self-hosted runner or document a manual
  pre-release gate in [`RUNNERS.md`](./RUNNERS.md).
- **Lockfiles.** `pyproject.toml`s are not yet paired with `uv.lock` files.
  Add `uv lock` outputs so production builds are deterministic.
- **Model-weight checksum verification** on auto-download (see [`SECURITY.md`](./SECURITY.md)).

## Considered, not committed

- **Async/batched video as a job queue.** Large videos are scored synchronously
  today, capped by `MAX_VIDEO_FRAMES`. A job-queue or chunked-streaming mode
  could lift the cap without long-held connections.
- **Annotated-image output.** A future offering could return a rendered
  annotated image/video (via `supervision` annotators) alongside the structured
  detections.
- **Instance segmentation.** RF-DETR ships `RFDETRSeg*` variants returning masks.
  A `segmentation` capability could reuse most of this runner.
- **Plus variants (XLarge/2XLarge).** Higher accuracy, but require `rfdetr_plus`
  under **PML 1.0** — explicitly out of scope for the permissive default build.
  Would need a license review and a [`CORE-BELIEFS.md`](./CORE-BELIEFS.md) change.
- **Custom lints for runner invariants.** Mechanical check that the Dockerfile
  sets `CAPABILITY_NAME`, exposes 8080, has a HEALTHCHECK, etc.

## Completed

See [`CHANGELOG.md`](./CHANGELOG.md).

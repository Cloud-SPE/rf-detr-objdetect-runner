# SHARED-BASE-IMAGES

One shared base image underpins the runner.

**This base is a build artifact — tagged `local/` and never pushed to a
public registry.** Only the prod runner (under `${REGISTRY}/`, default
`tztcloud/`) ships to Docker Hub.

## `local/cuda13-python-base:<tag>`

| Property | Value |
|---|---|
| Dockerfile | [`infra/dockerfiles/cuda13-python-base.Dockerfile`](./infra/dockerfiles/cuda13-python-base.Dockerfile) |
| Upstream | `nvidia/cuda:13.2.1-runtime-ubuntu24.04` |
| What it provides | CUDA 13 runtime + `uv`-managed Python 3.13 + empty `/opt/venv` + `ca-certificates` + `curl` |
| Consumers | `rf-detr-objdetect-runner` |
| Approximate size | ~3.5 GB (CUDA libraries dominate) |

The runner adds runtime-only apt packages in its own runtime stage
(`ffmpeg`, `libgl1`, `libglib2.0-0` for video decoding + headless OpenCV).

## Consumer ↔ base mapping

```text
rf-detr-objdetect-runner   ──► cuda13-python-base
```

This base is identical to the one used by the sibling Livepeer runner repos
(YOLO object-detection + the OpenAI-shaped runners), so a host pulls one base
for all runner families.

## Why a builder/runtime split

The runner's Dockerfile multi-stages on top of this base: the builder stage
installs PyTorch + the `rfdetr` package + deps, and the runtime stage copies
only the resulting venv into a fresh base + the runtime apt packages it actually
uses — so build-essential never ships in the final image.

## Adding a new base

If you find yourself adding a second base (e.g. a CPU-only helper), first ask:

1. Could this be `apt-get install -y <foo>` in the existing consumer instead?
2. Is the new dep used by a consumer that genuinely can't sit on the CUDA base,
   and large enough (>100 MB) that factoring it out is worth a new base image?

If both answers are yes, write the Dockerfile under `infra/dockerfiles/`,
add a build helper to [`build-images.sh`](./build-images.sh), and document the
consumer mapping here.

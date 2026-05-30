# DESIGN

One-page mental model. Read [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the
structural picture.

## What this repo is

A bundle of Docker images that present a custom object-detection HTTP endpoint
to the Livepeer capability broker, backed by RF-DETR (Apache-2.0). The runner is
a workload binary that runs as one process per broker-dispatched container; the
broker is the client, the runner is the server.

## Mental model

**One image per capability.** The broker forwards a paid request to the runner;
the runner does the work and returns the response. The runner is stateless:
per-job in-memory state plus a per-process model load. No DB.

**Three control knobs** (see [`CORE-BELIEFS.md`](./CORE-BELIEFS.md)):

- `CAPABILITY_NAME` — image-tag-pinned canonical capability identity.
- `DEVICE` — torch device (default `cuda`; fail-fast if no GPU).
- `METRICS_ENABLED` — opt-in `/metrics` exposition.

Plus per-capability keys (see [`RUNNERS.md`](./RUNNERS.md) for the full list,
or [`infra/env/`](./infra/env/) for a copy-able template).

## Inference stack

RF-DETR (`from rfdetr import RFDETRNano`) on PyTorch. The runner accepts an
image or a video — base64, data URL, or http(s) URL — runs `model.predict()`,
and returns structured detections as JSON. `predict()` returns a
`supervision.Detections` (boxes, scores, class ids + names); the runner
flattens it into `{label, score, box:[x1,y1,x2,y2]}`.

RF-DETR exposes no streaming-video predict, so video inputs are decoded
frame-by-frame with OpenCV (`cv2.VideoCapture`) — which also gives a reliable
fps for `timestamp` mapping — and each frame is scored individually up to
`MAX_VIDEO_FRAMES`.

Default model is `rf-detr-nano`; `rf-detr-{nano,small,medium,large}` are
selectable via `MODEL_ID`, or a path to a fine-tuned `.pth`/`.pt` checkpoint
under `MODEL_DIR`. Weights resolve from `MODEL_DIR` (via `RF_HOME`) if present,
otherwise RF-DETR auto-downloads them on first load — so a fresh container with
an empty `/models` self-provisions. There is no separate downloader image; for
offline/no-egress hosts, pre-stage weights into the model volume (see
[`RUNNERS.md`](./RUNNERS.md)).

RF-DETR's input resolution is model-bound (Nano 384 / Small 512 / Medium 576 /
Large 704). `DEFAULT_IMAGE_SIZE=0` means "use the model's native resolution";
a non-zero `image_size` is passed to `predict(shape=(s,s))` and must be divisible
by the backbone block size or RF-DETR rejects it (surfaced as a 400).

## Why permissive (Apache-2.0)

The sibling YOLO runner is AGPL-3.0 because Ultralytics is AGPL-3.0. RF-DETR
(Roboflow) is Apache-2.0, with Apache-2.0 weights for Nano/Small/Medium/Large.
That removes the copyleft + AGPL §13 network-use source-offer burden, which is
the entire reason this repo exists. (The XLarge/2XLarge Plus variants are PML 1.0
and are not shipped by default — see [`NOTICE`](./NOTICE).)

## Shared Python base image

`cuda13-python-base` is the CUDA 13 Python base inheriting from
`nvidia/cuda:13.2.1-runtime-ubuntu24.04` with `uv`-managed Python 3.13 and an
empty `/opt/venv`. Used by `rf-detr-objdetect-runner`.

The runner's Dockerfile multi-stages on top: the builder stage installs
PyTorch + the `rfdetr` package + runner deps into the venv; the runtime stage
copies the venv into a fresh base image and adds only runtime apt packages
(`ffmpeg`, `libgl1` for video decoding + headless OpenCV).

## Why uv

Replaces pip in every Python image. Faster installs, lockfile-friendly, manages
standalone Python builds — meaning the CUDA base can host Python 3.13 cleanly
without depending on Ubuntu's system Python.

## Why CUDA 13 + cu128 PyTorch wheels (today)

We pin the runtime base to CUDA 13 because the target hardware is current
(RTX 4090 / 5090). PyTorch's CUDA 13 wheels were not stable at lift time; we
install the latest CUDA 12.x wheels (`cu128`) on the CUDA 13 base — CUDA
forward-compat handles the gap. Bumping to `cu130` once PyTorch publishes it is
a one-line change in [`build-images.sh`](./build-images.sh)
(`PYTORCH_INDEX_URL`). Tracked in [`PLANS.md`](./PLANS.md).

## What stays out of this repo

- **Customer auth + billing.** Lives upstream of the broker.
- **Payment validation.** Broker-side; the runner sees only fully-authenticated requests.
- **Capability registration.** The orch-coordinator scrapes the runner's
  `GET /object-detection/options` endpoint.
- **Mode dispatch + extractor logic.** Lives in the capability broker.
- **Wire-protocol middleware / gateway adapters.** Gateway-tier, not runner-tier.

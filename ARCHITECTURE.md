# ARCHITECTURE

Top-level domain map. Read [`DESIGN.md`](./DESIGN.md) for the one-page mental
model; read this for the structural picture.

## Position in the broader system

This repo is a **workload-binary tier** for the object-detection capability.
It sits behind the capability broker — broker is the client, runner is the
server. The broker handles auth, billing, payment validation, and dispatch;
the runner receives a fully-authenticated HTTP request and does the work.

```text
   capability-broker (orch host)
       │ Livepeer-Mode dispatch
       │ POST /v1/cap → forwards to a configured backend per host-config.yaml
       │
       └──► /v1/detections   → rf-detr-objdetect-runner   (RF-DETR)
```

## Layered model

Within the runner, code is organized into a small fixed set of layers:

- **Entrypoint** (`__main__.py`) — wire env → service.
- **Service** (`app.py`) — HTTP handlers; queue management; usage reporting.
- **Loader** (`rfdetr_loader.py`) — model load, inference-optimization + warm-up,
  image/video inference, input decoding.
- **Probe** (`gpu_probe.py`) — startup-time GPU validation.

Cross-cutting concerns enter through explicit configuration:

- **Capability identity**: `CAPABILITY_NAME` env var (one value per image).
- **Device**: `DEVICE=cuda|cpu` with fail-fast on cuda + no GPU.
- **Metrics**: `METRICS_ENABLED=true` exposes `/metrics`.
- **Offering**: `/etc/runner/offering.yaml` baked into the image at build
  time; provides the broker with default options + rate-card hints.

## Image hierarchy

One shared base ([`SHARED-BASE-IMAGES.md`](./SHARED-BASE-IMAGES.md)):

```text
nvidia/cuda:13.2.1-runtime-ubuntu24.04          cuda13-python-base            ← gpu runner
   └── + uv-managed Python 3.13                      ↑
                                                     └── rf-detr-objdetect-runner  (+ ffmpeg, libgl1)
```

## Why RF-DETR (vs. the sibling YOLO runner)

The sibling `livepeer-modules-object-detection-runner` serves Ultralytics YOLO,
which is AGPL-3.0. This repo exists to offer the same `object-detection`
capability under a **permissive (Apache-2.0)** license by swapping in RF-DETR
(Roboflow). The broker contract, HTTP surface, and packaging are identical; only
the inference library and license differ.

## Inference stack

RF-DETR (`from rfdetr import RFDETRNano` / `Small` / `Medium` / `Large`) on
PyTorch. Each variant is a `RFDETR` subclass; `model.predict()` returns a
`supervision.Detections`. The runner accepts an image or a video — base64,
data URL, or http(s) URL — runs `predict()`, and returns structured detections
as JSON. RF-DETR has no streaming-video API, so video inputs are decoded
frame-by-frame with OpenCV and each frame is scored individually.

## Build context contract

Every Dockerfile in `infra/dockerfiles/` is built with **build context = repo
root**. This is what lets a Dockerfile COPY from `infra/offerings/` and from
its runner's source directory in the same image without volume mounts.

## What's deliberately out of scope

- **Customer auth, billing, payment validation.** Lives upstream of the broker.
- **Capability registration.** The orch-coordinator scrapes
  `GET /<capability>/options` from the running runner.
- **Mode dispatch + extractor logic.** Lives in the capability broker.
- **Wire-protocol middleware.** Lives in the gateway tier upstream of the broker.
- **Training / fine-tuning RF-DETR.** This repo only serves inference. Training
  lives in upstream [RF-DETR](https://github.com/roboflow/rf-detr); a fine-tuned
  checkpoint can be served by pointing `MODEL_ID` at its `.pth`/`.pt` file.

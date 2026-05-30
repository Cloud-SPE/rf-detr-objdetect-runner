# RUNNERS

Per-runner reference. One H2 per image: purpose, endpoints, configuration,
build, deployment notes. Cross-cutting invariants live in
[`RUNNER-INVARIANTS.md`](./RUNNER-INVARIANTS.md); contract details in
[`BROKER-CONTRACT.md`](./BROKER-CONTRACT.md).

---

## rf-detr-objdetect-runner

Python FastAPI runner serving `/v1/detections`. Loads an RF-DETR model at
startup, optimizes it for inference, keeps it warm on GPU, and returns
structured detections for an image or a video.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/detections` | Detect objects in an image or video |
| GET | `/healthz` | 200 once warm; 503 during load |
| GET | `/options` and `/object-detection/options` | Capability discovery |
| GET | `/metrics` | opt-in via `METRICS_ENABLED=true` |

### Request

Exactly one of `image` / `video` is required. Each accepts a base64 string, a
`data:` URL, or an `http(s)://` URL.

| Field | Type | Default | Purpose |
|---|---|---|---|
| `model` | string | — | Informational; the served model is image-tag-pinned via `MODEL_ID` |
| `image` | string | — | Image input (b64 / data URL / URL) |
| `video` | string | — | Video input (b64 / data URL / URL) |
| `conf_threshold` | float | `0.5` | Minimum confidence to report a detection |
| `image_size` | int | `0` | `0` = model-native resolution; else a square side divisible by the backbone block size |
| `max_detections` | int | `300` | Per-image / per-frame cap |

### Response

Image inputs return a flat `detections` array; video inputs return a `frames`
array (one entry per frame). Boxes are `[x1, y1, x2, y2]` in pixel coordinates.

```jsonc
// image
{
  "created": 1748000000,
  "model": "rf-detr-nano",
  "detections": [{"label": "dog", "score": 0.85, "box": [61.9, 247.7, 652.3, 930.8]}],
  "usage": {"images": 1, "total_work_units": 1}
}
// video
{
  "created": 1748000000,
  "model": "rf-detr-nano",
  "frames": [{"index": 0, "timestamp": 0.0, "detections": [ ... ]}],
  "usage": {"frames": 120, "total_work_units": 120}
}
```

Work units are also emitted in the `X-Livepeer-Work-Units` response header
(images → 1; video → frames scored).

### Configuration

| Env var | Default | Purpose |
|---|---|---|
| `CAPABILITY_NAME` | `object-detection` | Canonical capability identity |
| `MODEL_ID` | `rf-detr-nano` | `rf-detr-{nano,small,medium,large}` or a path to a `.pth`/`.pt` checkpoint under `MODEL_DIR` |
| `MODEL_DIR` | `/models` | Local weight cache |
| `RF_HOME` | `/models` | RF-DETR weight cache dir; aligned with `MODEL_DIR` so downloads land in the volume |
| `RUNNER_PORT` | `8080` | HTTP bind |
| `DEVICE` | `cuda` | torch device; fail-fast on cuda + no GPU |
| `MAX_QUEUE_SIZE` | `5` | 429 threshold |
| `DEFAULT_CONF` | `0.5` | Default confidence threshold |
| `DEFAULT_IMAGE_SIZE` | `0` | `0` = model-native resolution |
| `MAX_DETECTIONS` | `300` | Per-image / per-frame detection cap |
| `MAX_VIDEO_FRAMES` | `1800` | Hard cap on frames scored per video request |
| `OPTIMIZE_FOR_INFERENCE` | `true` | Call `model.optimize_for_inference()` at startup |
| `INFERENCE_COMPILE` | `false` | JIT-trace the model. Off by default — the trace deep-copies the model, a transient VRAM spike that can OOM small cards |
| `INFERENCE_DTYPE` | `float32` | `float32` or `float16`. fp16 roughly halves VRAM (storage win on all CUDA cards; tensor-core speedup only on Ampere+) |
| `METRICS_ENABLED` | `false` | Opt-in `/metrics` |

Offering details (models, rate-card hints) live at `/etc/runner/offering.yaml`
(baked from `infra/offerings/rf-detr-objdetect-runner.yaml`).

### Models

| `MODEL_ID` | Class | Resolution | License | Notes |
|---|---|---|---|---|
| `rf-detr-nano` | `RFDETRNano` | 384 | Apache-2.0 | Fastest, lowest VRAM. Default. |
| `rf-detr-small` | `RFDETRSmall` | 512 | Apache-2.0 | |
| `rf-detr-medium` | `RFDETRMedium` | 576 | Apache-2.0 | |
| `rf-detr-large` | `RFDETRLarge` | 704 | Apache-2.0 | Highest accuracy of the permissive set. |

> The XLarge / 2XLarge variants require `rfdetr_plus` (**PML 1.0**) and are
> deliberately not selectable here. See [`CORE-BELIEFS.md`](./CORE-BELIEFS.md) #13.

### GPU prerequisites

NVIDIA GPU. RF-DETR Nano is tiny; Large fits comfortably on modern cards.
Driver: NVIDIA 535+. The runtime image is on a CUDA 13 base, which forward-compats
with older driver versions.

Single-image VRAM (fp32). `nano` @ 384px is **measured at ~380 MiB resident**
(GTX 1650, CUDA-13 base + cu128 torch, `compile=false`) — far lighter than
typical DETR estimates. The larger variants are not yet measured; rough upper
bounds: `small` ~1–1.5 GB · `medium` ~1.5–2 GB · `large` ~2.5–4 GB. Video scores
one frame at a time, so it needs no more than a single image.

**Low-VRAM hosts (≤6 GB).** Keep `INFERENCE_COMPILE=false` (the default) to avoid
the JIT-trace memory spike, and set `INFERENCE_DTYPE=float16` to roughly halve
memory. Measured: `nano` fp32 fits a 4 GB card with room to spare (~380 MiB);
`small`/`medium` should fit comfortably; `large` is the only one likely to be
tight on 4 GB.

### DEVICE=cpu fallback

CPU inference works but is markedly slower, especially for video. The
fail-fast probe applies if `DEVICE=cuda` is set without a GPU available.

### Metrics

When `METRICS_ENABLED=true`, `GET /metrics` emits Prometheus exposition:
`runner_requests_total{capability,status}`, `runner_request_duration_seconds{capability}`,
`runner_queue_depth`, `runner_model_loaded`, and the custom
`detection_frames_processed_total` (video frames scored). Default-off means zero
overhead when not scraped.

### Model setup

No separate downloader is needed. If `MODEL_DIR` has no matching weights,
RF-DETR auto-downloads them on first model load (a one-time cold-start cost —
nano is ~349 MB). Weights cache under `RF_HOME`, which the image sets to
`/models` so they persist in the `ai-detection-models` volume.

For **offline / no-egress hosts**, pre-stage the weight file into the shared
volume before starting the runner so it never reaches out at runtime:

```bash
# Copy a .pth you already have into the named volume via a throwaway container.
docker run --rm -v ai-detection-models:/models -v "$PWD:/src" alpine \
  cp /src/rf-detr-nano.pth /models/rf-detr-nano.pth
```

RF-DETR resolves bare weight filenames against `RF_HOME` (`/models`), so a file
named `rf-detr-nano.pth` in the volume is used as-is with no download. To serve
a fine-tuned model, set `MODEL_ID` to its checkpoint path under `/models`.

### Build

amd64-only:

```bash
./build-images.sh build rf-detr-objdetect-runner
```

### Broker wiring

```yaml
- id: "object-detection"
  offering_id: "rf-detr-nano"
  interaction_mode: "http-reqresp@v0"
  work_unit:
    name: "frames"
    extractor:
      type: "response-header"
      header: "X-Livepeer-Work-Units"
      default: 0
  health:
    probe:
      type: "http-status"
      config: { url: "http://rf_detr_objdetect_runner:8080/healthz" }
  backend:
    transport: "http"
    url: "http://rf_detr_objdetect_runner:8080/v1/detections"
    auth: "none"
  extra:
    provider: "rf-detr-objdetect-runner"
```

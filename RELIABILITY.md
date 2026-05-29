# RELIABILITY

Operational invariants the runner upholds. These are mechanical contracts the
broker depends on.

## Lifecycle

1. **Container start** — process boots; Python imports; logging configured.
2. **GPU probe** — if `DEVICE=cuda`, verify CUDA visible. On failure,
   **exit non-zero** before model load. Operators must set `DEVICE=cpu` to
   fall back.
3. **Model load** — pull weights from `MODEL_DIR` (or auto-download on first
   run via `RF_HOME`) into GPU/CPU memory; optimize for inference; run a warmup
   pass.
4. **Listener up** — bind `:${RUNNER_PORT}` (default `8080`).
5. **Healthy** — `GET /healthz` returns 200. Before this, returns 503.

## HTTP endpoints

| Path | Behavior |
|---|---|
| `POST /v1/detections` | The work. Returns the custom detection-shaped JSON. |
| `GET /healthz` | 200 once warm; 503 during load or after critical fault. |
| `GET /<capability>/options` | Structured options payload for broker hydration. |
| `GET /metrics` | Prometheus exposition. **Opt-in via `METRICS_ENABLED=true`.** |

Per-runner details in [`RUNNERS.md`](./RUNNERS.md); cross-cutting shape rules
in [`RUNNER-INVARIANTS.md`](./RUNNER-INVARIANTS.md).

## Failure modes

- **GPU absent with `DEVICE=cuda`** — exit non-zero at startup. Loud failure.
- **Model load failure** — log structured error; exit non-zero. Container
  restarts under orchestrator; broker's healthcheck flaps to unhealthy.
- **Request queue full** — return 429 with `Retry-After`. Threshold is
  `MAX_QUEUE_SIZE`.
- **OOM during inference** — return 507; rely on orchestrator to recycle the
  container if torch memory state is unrecoverable.
- **Malformed input** (missing/both of image+video, undecodable payload,
  `image_size` not divisible by the backbone block size) — return 400 with a
  structured error body.

## Work-unit reporting (billing-adjacent, but the broker handles billing)

| Input | Work units | Mechanism |
|---|---|---|
| Image | `1` | `usage.total_work_units` in body + `X-Livepeer-Work-Units` header |
| Video | frames scored | `usage.total_work_units` in body + `X-Livepeer-Work-Units` header |

The broker maps the runner to the correct extractor via `host-config.yaml`.

## Metrics surface (when `METRICS_ENABLED=true`)

Prometheus exposition at `/metrics`. Baseline counters:

- `runner_requests_total{capability,status}`
- `runner_request_duration_seconds{capability}`
- `runner_queue_depth`
- `runner_model_loaded`

Custom per-runner metrics (e.g., `detection_frames_processed_total`) extend the
baseline as needed.

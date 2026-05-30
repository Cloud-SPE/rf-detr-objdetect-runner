# QUALITY_SCORE

Per-image grade and known gaps. Update in the same PR that changes the bar.

Grade scale:

- **A** — production-bar; gaps documented; on-call signed off.
- **B** — works end-to-end; gaps known and tracked.
- **C** — scaffold; builds; not yet exercised under real load.
- **D** — known-broken or missing critical path; do not deploy.

## Current grades (v0.1.0 — initial scaffold)

| Image | Grade | Notes |
|---|---|---|
| `cuda13-python-base` | B | CUDA 13 + uv-managed Python 3.13; PyTorch via cu128 wheels; built + ran on a GPU host (GTX 1650) |
| `rf-detr-objdetect-runner` | B | Built and smoke-tested on GPU: nano weights auto-downloaded, image + video `POST /v1/detections` both return correct shapes; cu128-on-CUDA13 + `rfdetr` stack confirmed working. Image slimmed ~0.6 GB by pruning triton + caches/tests (the bundled CUDA libs can't be removed — torch links them at import). `/metrics` now emits real Prometheus counters when `METRICS_ENABLED=true` |

## GPU smoke (2026-05-29, GTX 1650 / 4 GB, driver 580)

- Build: `./build-images.sh build` clean (base 2.51 GB, runner **9.9 GB** —
  10.6 GB before the triton/cache prune).
- Startup: nano weights (349 MB) auto-downloaded to the volume; model loaded in
  ~17 s; `optimize_for_inference(compile=False, dtype=float32)` + warmup ~3 s;
  `/healthz` → 200.
- Image (`dog.jpg` URL): dog 0.85 / person 0.77 / car 0.52, correct boxes,
  `X-Livepeer-Work-Units: 1`.
- Video (30-frame clip): 30 frames scored, timestamps populated,
  `usage.frames=30`, `X-Livepeer-Work-Units: 30`.
- VRAM: nano fp32 @ 384px ≈ **380 MiB resident** (per-process).

## Cross-cutting gaps tracked here

- **End-to-end smoke against a running broker** — none yet executed (runner
  smoke done in isolation).
- **Runner image size** — slimmed ~0.6 GB by pruning triton + bytecode caches +
  torch tests (GPU-verified safe). Still well above the < 6 GB target in
  [`PRODUCT_SENSE.md`](./PRODUCT_SENSE.md). The bulk is torch + its bundled CUDA
  libs (cudnn/cublas/cusparse/cusparselt/nccl/nvshmem/cusolver/cufft/...), which
  **cannot be pruned** — torch hard-links them at import. Real wins need a smaller
  base image, not lib removal (see [`PLANS.md`](./PLANS.md)).
- **`rfdetr` version pin** — pinned to `rfdetr==1.7.1` (the `RFDETRNano/Small/
  Medium/Large` classes and `predict(include_source_image=...)` landed by 1.7.0).
  Revisit on each upstream release.
- **`transformers` / `torch` compatibility** — `rfdetr` requires recent
  `transformers` (DINOv2 backbone) and `torch>=2.2`; the cu128-on-CUDA13 + that
  matrix is unverified on the target hardware.
- **Video throughput** — frames are scored one at a time; batched per-frame
  inference is unmeasured (see [`PLANS.md`](./PLANS.md)).
- **Image size measurement** — not yet recorded; should land before any grade
  promotes above C.
- **Reproducible builds** — no `uv.lock` files yet (see [`PLANS.md`](./PLANS.md)).

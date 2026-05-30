# Changelog

All notable changes to this repo. Format roughly follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [v0.1.0] — 2026-05-29

Initial scaffold of the standalone RF-DETR object-detection runner repo — the
permissively-licensed (Apache-2.0) sibling of the Ultralytics-YOLO
`livepeer-modules-object-detection-runner`. Includes:

- **Object-detection runner**: `rf-detr-objdetect-runner` (Python — RF-DETR)
  serving a custom `POST /v1/detections` for image and video inputs, returning
  structured `{label, score, box}` detections. Images go through
  `RFDETR.predict()`; videos are decoded frame-by-frame with OpenCV. Weights
  auto-download on first model load (no separate downloader image).
- **Models**: `rf-detr-{nano,small,medium,large}` (Apache-2.0). XLarge/2XLarge
  Plus variants (PML 1.0) are deliberately excluded from the default build.
- **Inference tuning**: `OPTIMIZE_FOR_INFERENCE` / `INFERENCE_COMPILE` (off by
  default to avoid a JIT-trace VRAM spike) / `INFERENCE_DTYPE` (set `float16` to
  halve VRAM on small cards).
- **Metrics**: opt-in `GET /metrics` (`METRICS_ENABLED=true`) emits Prometheus
  counters/gauges/histograms (`runner_requests_total`, `runner_queue_depth`,
  `runner_model_loaded`, `detection_frames_processed_total`, …).
- **Shared base**: `cuda13-python-base` (CUDA 13 + Python 3.13), shared with the
  sibling Livepeer runner repos.
- **Build orchestration**: single `build-images.sh` at repo root.
- **Infra layout**: docker-compose overlay, offering manifest, and env template
  centralized under `infra/`.
- **CI**: GitHub Actions workflows for PR builds, tagged releases, and weekly
  doc-gardening.
- **License**: Apache-2.0 (RF-DETR is Apache-2.0). No AGPL §13 source-offer
  obligation, unlike the sibling YOLO runner. Provenance is recorded via the
  `org.opencontainers.image.source` image label and `extra.source_url` in
  `GET /object-detection/options`.
- **Upstream dependency**: the runner depends on the published `rfdetr` PyPI
  package, pinned to `rfdetr==1.7.1`. RF-DETR source is not vendored into the repo.

[v0.1.0]: https://github.com/Cloud-SPE/livepeer-modules-object-detection-rf-detr-runner/releases/tag/v0.1.0

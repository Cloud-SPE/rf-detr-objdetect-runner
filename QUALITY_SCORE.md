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
| `cuda13-python-base` | C | CUDA 13 + uv-managed Python 3.13; PyTorch via cu128 wheels; shared with the sibling runner repos |
| `object-detection-runner` | C | Multi-stage; RF-DETR + cu128-on-CUDA13 compat unverified; no end-to-end GPU smoke run yet |

## Cross-cutting gaps tracked here

- **End-to-end smoke against a running broker** — none yet executed.
- **GPU runtime validation** — Dockerfiles authored, not yet built on a GPU host.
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

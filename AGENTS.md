# AGENTS.md

This repo is the standalone home for the **RF-DETR object-detection runner** that
the Livepeer capability broker forwards paid jobs to. It follows the same harness
and packaging conventions as the sibling Ultralytics-YOLO
`livepeer-modules-object-detection-runner` repo, scoped to one capability, but
swaps in a permissively-licensed (Apache-2.0) detector.

This file is a **map**, not a manual. Start here, then navigate to the deeper
sources of truth listed below.

## Operating principles

Inherited from the agent-first harness pattern in
[`docs/references/openai-harness-engineer.md`](./docs/references/openai-harness-engineer.md):

- **You steer; the agent executes.** Humans set intent; tools and feedback loops do the rest.
- **The repo is the system of record.** If it isn't checked in, it doesn't exist.
- **Progressive disclosure.** This file is a *map*, not a manual.
- **Enforce invariants, not implementations.** Constraints in lints/CI; choices in code.
- **Throughput over ceremony.** Short-lived PRs; fix-forward over block.

Component-specific principles (read [`CORE-BELIEFS.md`](./CORE-BELIEFS.md) before
load-bearing decisions):

- **Runners are blind to customer identity.** No auth, billing, or payment
  validation inside the runner.
- **Capability identity is image-tag-pinned.** One `CAPABILITY_NAME` per image.
- **GPU probe fails fast.** The runner exits non-zero if `DEVICE=cuda` and no GPU.
- **Metrics are opt-in.** `METRICS_ENABLED=true` exposes `/metrics`.
- **Multi-arch policy.** The ML runner ships amd64-only (CUDA stack).
- **Docker-first.** Every gesture is a docker invocation; no host toolchain.
- **Stay permissive.** RF-DETR Nano/Small/Medium/Large are Apache-2.0; the
  XLarge/2XLarge Plus variants are PML 1.0 and are NOT shipped by default.

## Where to look

| Question | File |
|---|---|
| What is this repo? | [`README.md`](./README.md) |
| Top-level domain map | [`ARCHITECTURE.md`](./ARCHITECTURE.md) |
| One-page mental model | [`DESIGN.md`](./DESIGN.md) |
| What's on the roadmap? | [`PLANS.md`](./PLANS.md) |
| Who consumes this runner? | [`PRODUCT_SENSE.md`](./PRODUCT_SENSE.md) |
| Per-image grade + gaps | [`QUALITY_SCORE.md`](./QUALITY_SCORE.md) |
| Reliability invariants | [`RELIABILITY.md`](./RELIABILITY.md) |
| Trust + security model | [`SECURITY.md`](./SECURITY.md) |
| Core beliefs binding any change | [`CORE-BELIEFS.md`](./CORE-BELIEFS.md) |
| Broker ↔ runner HTTP contract | [`BROKER-CONTRACT.md`](./BROKER-CONTRACT.md) |
| What runners see vs. what broker handles | [`TRUST-MODEL.md`](./TRUST-MODEL.md) |
| Allowed `CAPABILITY_NAME` values | [`CANONICAL-CAPABILITIES.md`](./CANONICAL-CAPABILITIES.md) |
| Shared base images + inheritance | [`SHARED-BASE-IMAGES.md`](./SHARED-BASE-IMAGES.md) |
| Per-runner HTTP surface invariants | [`RUNNER-INVARIANTS.md`](./RUNNER-INVARIANTS.md) |
| Per-runner details + operator runbooks | [`RUNNERS.md`](./RUNNERS.md) |
| Release history | [`CHANGELOG.md`](./CHANGELOG.md) |
| The harness pattern that shapes this repo | [`docs/references/openai-harness-engineer.md`](./docs/references/openai-harness-engineer.md) |
| Upstream model library | [RF-DETR on GitHub](https://github.com/roboflow/rf-detr) (published as the `rfdetr` PyPI package) |

## Components

One runner image, built on one shared base. Source under its subdir;
Dockerfiles under [`infra/dockerfiles/`](./infra/dockerfiles/); the compose
overlay under [`infra/compose/`](./infra/compose/); the offering manifest under
[`infra/offerings/`](./infra/offerings/); the env template under
[`infra/env/`](./infra/env/).

- `rf-detr-objdetect-runner/` — Python (FastAPI) RF-DETR detection. Weights
  resolve from `MODEL_DIR` (via `RF_HOME`) if present, otherwise RF-DETR
  auto-downloads them on first model load — no separate downloader image.

The runner depends on the published [`rfdetr`](https://pypi.org/project/rfdetr/)
PyPI package (pinned in `rf-detr-objdetect-runner/pyproject.toml`); the upstream
RF-DETR source is **not vendored** into this repo.

## Doing work in this repo

- **Build everything**: `./build-images.sh build`. Validate compose:
  `./build-images.sh validate`. See [`build-images.sh`](./build-images.sh) for
  subcommands.
- **Default tag**: `v0.1.0`. Default registry: `tztcloud`. Override via
  `TAG=` and `REGISTRY=` env vars.
- **All gestures are Docker-first.** Do not introduce steps that require host
  Python.
- **Build context is repo root.** Every Dockerfile in `infra/dockerfiles/`
  expects to be built with `-f infra/dockerfiles/<name>.Dockerfile .`
- **Capability names are canonical.** See
  [`CANONICAL-CAPABILITIES.md`](./CANONICAL-CAPABILITIES.md). One value per image.

## What lives elsewhere

- **Capability broker.** The orch-side dispatcher that forwards requests to
  this runner. Lives in a sibling repo; the runner only sees fully-authenticated
  HTTP requests at its declared endpoint.
- **Customer auth, billing, payment validation.** Handled upstream of the
  runner. The runner is blind to customer identity.
- **The Ultralytics-YOLO object-detection runner.** Lives in the sibling
  `livepeer-modules-object-detection-runner` repo (AGPL-3.0).
- **OpenAI-shaped runners (chat, embeddings, audio, image-gen, rerank).** Live
  in the sibling `livepeer-modules-openai-runners` repo.

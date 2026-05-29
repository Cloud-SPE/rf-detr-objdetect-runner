# PRODUCT_SENSE

Who uses this runner and what they're optimizing for.

## Why this runner exists

It is the **permissively-licensed** alternative to the sibling Ultralytics-YOLO
object-detection runner. Operators who can't or won't take on AGPL-3.0
obligations (copyleft + §13 network-use source-offer) pick this RF-DETR runner
instead and get the same `object-detection` capability under Apache-2.0.

## Direct consumer: the capability broker

The capability broker is the only direct consumer. It receives requests from
the gateway tier, validates payment, picks a runner per `host-config.yaml`,
and forwards the request. The runner sees only fully-authenticated HTTP at its
declared endpoint plus two informational headers (`Livepeer-Capability`,
`Livepeer-Offering`).

What the broker needs from the runner:

- A stable HTTP surface for the capability.
- A `GET /healthz` that returns 200 once warm.
- A `GET /<capability>/options` for runtime capability discovery.
- A way to report work-units for billing (`usage.total_work_units` in the
  body and the `X-Livepeer-Work-Units` response header).
- Optional `/metrics` for operator observability.

## Indirect consumers

**Orch operators.** Run the broker + runner on their own hardware. They want
predictable builds, lean images, fail-fast startup, a permissive license, and
clear `/metrics` when opted in.

**Application developers.** Hit the gateway and get back structured detections
they can act on — bounding boxes, labels, and confidence scores per image or
per video frame. The detection shape is identical to the YOLO runner's, so the
two are drop-in interchangeable from the client's perspective.

**Future runner authors.** When a new vision capability is added, the next
author should be able to copy this runner's Dockerfile + subdir and follow
[`RUNNER-INVARIANTS.md`](./RUNNER-INVARIANTS.md) to hit the bar.

## What's NOT a product concern of this repo

- End-user identity, billing, payment cryptography. Lives upstream.
- Routing decisions, multi-region failover. Lives in the gateway.
- Long-term storage of inputs/outputs. The runner is stateless by design.
- UI / dashboards. The operator console is a sibling product.
- Training / fine-tuning RF-DETR. Serving-only.

## Quality bar

The runner is "good" when:

1. It comes up clean on a supported GPU within ~30 seconds (model load +
   inference-optimization + warmup).
2. `GET /healthz` flips to 200 once the model is loaded.
3. The first real request returns within model-typical latency.
4. Failure modes (out-of-memory, malformed input, undecodable media) return
   appropriate HTTP status codes — not 500 stack traces.
5. `/metrics` (when enabled) emits the standard Prometheus exposition.
6. The Docker image is < 6 GB.

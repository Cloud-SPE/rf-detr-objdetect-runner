# SECURITY

Trust model + threat boundaries. The deep dive on what runners see vs. what
broker handles is in [`TRUST-MODEL.md`](./TRUST-MODEL.md); this file is the
defensive-posture summary.

## Trust boundary

```text
gateway  →  capability-broker  →  runner
            ^                     ^
            customer identity     paid HTTP request only
            payment validation
            mode dispatch
```

The runner sits **behind** the broker. It receives only HTTP requests that the
broker has already authenticated and validated payment for. The runner does not
see customer identity, API keys, or payment envelopes.

## What the runner can be trusted with

- **Inputs to the model** (image bytes, video bytes, or a URL to fetch). Treat
  as untrusted user input — already validated by the broker for size/type, but
  malicious payloads can still target the model or the decoder (oversized
  media, decompression bombs, SSRF via a hostile URL).
- **Its own offering manifest** (`/etc/runner/offering.yaml`). Read-only,
  baked at image build time.
- **Its model weights** (in `MODEL_DIR` volume). Treat as immutable.

## What the runner must NOT do

- **Decrypt or validate payment envelopes.** The `payment-daemon` upstream
  is the authority.
- **Authorize requests based on identity.** The broker passes only
  informational headers (`Livepeer-Capability`, `Livepeer-Offering`); these
  are not auth tokens.
- **Persist user inputs across requests.** Per-job state only; no DB.
  Temp video files are deleted after the request completes.
- **Initiate outbound calls to the gateway or broker.** The runner answers
  inbound HTTP; it doesn't talk back upstream. (Note: URL inputs cause the
  runner to fetch arbitrary URLs — both image URLs, fetched by `rfdetr`, and
  video URLs, fetched to a temp file. Operators that disallow SSRF should
  restrict inputs to base64/data-URL at the gateway.)

## Model-weight provenance

RF-DETR auto-downloads weights from Roboflow's hosted storage on first load
(unless pre-staged in `MODEL_DIR`). For no-egress or supply-chain-sensitive
hosts, pre-stage a verified weight file into the volume so the runner never
reaches out at runtime — see [`RUNNERS.md`](./RUNNERS.md).

## Hardening checklist

- [x] Runs as a non-root user (`runner`, UID 1000). The shared base creates the
  user once; the runtime stage `USER runner` after apt/COPY.
- [x] No shell in the runtime image entrypoint.
- [x] No build-time secrets in image layers.
- [x] Healthcheck doesn't reveal internal state to unauthenticated callers.
- [x] `/metrics` is opt-in and exposes only operational counters, no input data.
- [ ] SSRF guard / URL allow-list for `image`/`video` URL inputs (tracked in [`PLANS.md`](./PLANS.md)).
- [ ] Pin/verify model-weight checksums on auto-download (tracked in [`PLANS.md`](./PLANS.md)).
- [ ] Per-image SBOM published with each release (tracked in [`PLANS.md`](./PLANS.md)).

## Reporting

Security issues against the broker, gateway, or payment chain go upstream to
the Livepeer security team. Issues against this runner's Dockerfile or code go
to this repo's issue tracker with the `security` label.

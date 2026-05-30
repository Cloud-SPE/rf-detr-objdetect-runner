# CANONICAL-CAPABILITIES

The allowed `CAPABILITY_NAME` env-var values. One value per image. New
capabilities require a doc change here AND a runner image AND a broker
dispatch entry.

| Capability | Runner | Endpoint |
|---|---|---|
| `object-detection` | `rf-detr-objdetect-runner` (RF-DETR) | `POST /v1/detections` |

> This runner shares the `object-detection` capability name with the sibling
> Ultralytics-YOLO runner. They are interchangeable backends for the same
> capability: an operator picks one per host based on the license they want
> (RF-DETR → Apache-2.0; YOLO → AGPL-3.0). Only one should be wired to a given
> offering in a broker's `host-config.yaml` at a time.

## Capability shape

`object-detection` is **not** an OpenAI-standard capability — it defines its
own request/response shape (see [`BROKER-CONTRACT.md`](./BROKER-CONTRACT.md)
and [`RUNNERS.md`](./RUNNERS.md)):

```jsonc
// Request
{
  "model": "rf-detr-nano",         // optional; informational
  "image": "<b64 | data URL | http(s) URL>",   // image OR video, exactly one
  "video": "<b64 | data URL | http(s) URL>",
  "conf_threshold": 0.5,
  "image_size": 0,                 // 0 = model-native resolution
  "max_detections": 300
}

// Response (image)
{
  "created": 1748000000,
  "model": "rf-detr-nano",
  "detections": [{"label": "person", "score": 0.94, "box": [x1, y1, x2, y2]}],
  "usage": {"images": 1, "total_work_units": 1}
}

// Response (video) — one entry per frame
{
  "created": 1748000000,
  "model": "rf-detr-nano",
  "frames": [{"index": 0, "timestamp": 0.0, "detections": [ ... ]}],
  "usage": {"frames": 120, "total_work_units": 120}
}
```

Work units are also echoed in the `X-Livepeer-Work-Units` response header
(images → 1; video → frames scored).

## Rules

1. **Names are stable.** Renaming a capability is a breaking change. Add a
   new capability instead.
2. **One value per env var.** `CAPABILITY_NAME=object-detection` is valid;
   comma-separated lists are not.
3. **`/options` endpoint name follows the capability.** A runner with
   `CAPABILITY_NAME=object-detection` exposes `GET /object-detection/options`.
4. **Adding a new capability** requires:
   - A new entry in this table.
   - A new runner image (or extension to an existing one for related
     capabilities).
   - A new entry in the broker's `host-config.yaml` mapping the offering to
     the runner.
   - An update to [`RUNNERS.md`](./RUNNERS.md).

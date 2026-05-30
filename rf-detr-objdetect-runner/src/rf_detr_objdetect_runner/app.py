import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .gpu_probe import fail_fast_if_cuda_requested_without_gpu
from .rfdetr_loader import RFDetrDetector, decode_image_input, decode_video_to_path

MODEL_ID = os.environ.get("MODEL_ID", "rf-detr-nano")
CAPABILITY_NAME = os.environ.get("CAPABILITY_NAME", "object-detection")
MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
RUNNER_PORT = int(os.environ.get("RUNNER_PORT", "8080"))
MAX_QUEUE_SIZE = int(os.environ.get("MAX_QUEUE_SIZE", "5"))
DEVICE = os.environ.get("DEVICE", "cuda")
DEFAULT_CONF = float(os.environ.get("DEFAULT_CONF", "0.5"))
# 0 means "use the model's native resolution" (RF-DETR resolution is model-bound).
DEFAULT_IMAGE_SIZE = int(os.environ.get("DEFAULT_IMAGE_SIZE", "0"))
MAX_DETECTIONS = int(os.environ.get("MAX_DETECTIONS", "300"))
MAX_VIDEO_FRAMES = int(os.environ.get("MAX_VIDEO_FRAMES", "1800"))
# Inference-optimization knobs. Defaults are tuned for low-VRAM safety:
# optimize on, but no JIT compile (avoids the trace memory spike) and fp32.
# Set INFERENCE_DTYPE=float16 to roughly halve VRAM on small cards.
OPTIMIZE_FOR_INFERENCE = os.environ.get("OPTIMIZE_FOR_INFERENCE", "true").lower() in ("true", "1", "yes")
INFERENCE_COMPILE = os.environ.get("INFERENCE_COMPILE", "false").lower() in ("true", "1", "yes")
INFERENCE_DTYPE = os.environ.get("INFERENCE_DTYPE", "float32")
TMP_DIR = os.environ.get("TMP_DIR", "/tmp/object-detection")
METRICS_ENABLED = os.environ.get("METRICS_ENABLED", "false").lower() in ("true", "1", "yes")
# Apache-2.0: informational pointer to the corresponding source. Not a license
# obligation (Apache imposes no network-use source-offer), but kept so operators
# and the broker can advertise provenance.
SOURCE_URL = os.environ.get(
    "SOURCE_URL",
    "https://github.com/Cloud-SPE/livepeer-modules-object-detection-rf-detr-runner",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rf-detr-objdetect-runner")

_detector = RFDetrDetector()
_semaphore: Optional[asyncio.Semaphore] = None


class DetectionRequest(BaseModel):
    model: Optional[str] = None
    image: Optional[str] = Field(default=None, description="b64, data URL, or http(s) URL")
    video: Optional[str] = Field(default=None, description="b64, data URL, or http(s) URL")
    conf_threshold: float = Field(default=DEFAULT_CONF, ge=0.0, le=1.0)
    # 0 = model-native resolution; otherwise a square side divisible by the
    # backbone block size (validated by rfdetr, surfaced as a 400).
    image_size: int = Field(default=DEFAULT_IMAGE_SIZE, ge=0, le=4096)
    max_detections: int = Field(default=MAX_DETECTIONS, ge=1, le=10000)


class Detection(BaseModel):
    label: str
    score: float
    box: list[float]  # [x1, y1, x2, y2] in pixels


class FrameDetections(BaseModel):
    index: int
    timestamp: Optional[float] = None
    detections: list[Detection]


class DetectionResponse(BaseModel):
    created: int
    model: str
    detections: Optional[list[Detection]] = None  # image inputs
    frames: Optional[list[FrameDetections]] = None  # video inputs
    usage: dict


def _error(status: int, message: str, err_type: str) -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={"error": {"message": message, "type": err_type}},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _semaphore

    fail_fast_if_cuda_requested_without_gpu(DEVICE)
    _detector.load(
        MODEL_ID,
        MODEL_DIR,
        DEVICE,
        optimize=OPTIMIZE_FOR_INFERENCE,
        compile_model=INFERENCE_COMPILE,
        dtype=INFERENCE_DTYPE,
    )
    _semaphore = asyncio.Semaphore(MAX_QUEUE_SIZE)

    if METRICS_ENABLED:
        _M_MODEL_LOADED.set(1)
    logger.info(f"Object-detection runner ready — model={MODEL_ID}, queue_size={MAX_QUEUE_SIZE}")
    yield

    logger.info("Shutting down, releasing model...")
    if METRICS_ENABLED:
        _M_MODEL_LOADED.set(0)
    _detector.model = None
    if DEVICE.startswith("cuda"):
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


app = FastAPI(title="rf-detr-objdetect-runner", lifespan=lifespan)


def _detect_image_sync(req: DetectionRequest) -> list[dict]:
    image = decode_image_input(req.image)
    return _detector.detect_image(
        image, req.conf_threshold, req.image_size, req.max_detections
    )


def _detect_video_sync(req: DetectionRequest) -> list[dict]:
    source, is_temp = decode_video_to_path(req.video, TMP_DIR)
    try:
        frames = _detector.detect_video(
            source,
            req.conf_threshold,
            req.image_size,
            req.max_detections,
            MAX_VIDEO_FRAMES,
        )
    finally:
        if is_temp and os.path.isfile(source):
            try:
                os.remove(source)
            except OSError:
                pass
    return frames


@app.post("/v1/detections", response_model=DetectionResponse)
async def create_detections(req: DetectionRequest):
    if bool(req.image) == bool(req.video):
        raise _error(400, "exactly one of 'image' or 'video' is required", "invalid_request_error")

    if _semaphore.locked() and _semaphore._value == 0:
        raise HTTPException(
            status_code=429,
            detail={"error": {"message": f"Server busy — max queue size ({MAX_QUEUE_SIZE}) reached. Try again later.", "type": "rate_limit_error"}},
            headers={"Retry-After": "1"},
        )

    is_video = bool(req.video)
    async with _semaphore:
        loop = asyncio.get_event_loop()
        try:
            if is_video:
                frames = await loop.run_in_executor(None, _detect_video_sync, req)
            else:
                detections = await loop.run_in_executor(None, _detect_image_sync, req)
        except ValueError as exc:
            raise _error(400, str(exc), "invalid_request_error")
        except Exception as exc:
            if DEVICE.startswith("cuda") and "out of memory" in str(exc).lower():
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
                raise _error(507, "GPU out of memory. Try a smaller image_size.", "server_error")
            logger.exception("Detection failed")
            raise _error(500, f"Detection failed: {exc}", "server_error")

    if is_video:
        work_units = len(frames)
        if METRICS_ENABLED:
            _M_FRAMES.inc(work_units)
        body = DetectionResponse(
            created=int(time.time()),
            model=MODEL_ID,
            frames=[FrameDetections(**f) for f in frames],
            usage={"frames": work_units, "total_work_units": work_units},
        )
    else:
        work_units = 1
        body = DetectionResponse(
            created=int(time.time()),
            model=MODEL_ID,
            detections=[Detection(**d) for d in detections],
            usage={"images": 1, "total_work_units": work_units},
        )

    return JSONResponse(
        content=body.model_dump(exclude_none=True),
        headers={"X-Livepeer-Work-Units": str(work_units)},
    )


@app.get("/healthz")
async def healthz():
    if _detector.model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "loading", "model": MODEL_ID, "device": DEVICE},
        )
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE}


async def _options():
    return {
        "capability": CAPABILITY_NAME,
        "served_model_name": MODEL_ID,
        "extra": {
            "classes": list(_detector.names.values()),
            "default_conf_threshold": DEFAULT_CONF,
            "default_image_size": DEFAULT_IMAGE_SIZE,
            "model_resolution": _detector.resolution,
            "inference_dtype": INFERENCE_DTYPE,
            "max_detections": MAX_DETECTIONS,
            "max_video_frames": MAX_VIDEO_FRAMES,
            "license": "Apache-2.0",
            "source_url": SOURCE_URL,
        },
        "features": {
            "image": True,
            "video": True,
            "streaming": False,
        },
    }


app.add_api_route("/options", _options, methods=["GET"])
app.add_api_route(f"/{CAPABILITY_NAME}/options", _options, methods=["GET"])


if METRICS_ENABLED:
    import time as _time

    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    # Baseline runner metrics (see RELIABILITY.md) plus one custom detection counter.
    _M_REQUESTS = Counter(
        "runner_requests_total",
        "Detection requests by capability and HTTP status",
        ["capability", "status"],
    )
    _M_LATENCY = Histogram(
        "runner_request_duration_seconds",
        "Detection request wall-clock duration",
        ["capability"],
    )
    _M_QUEUE = Gauge("runner_queue_depth", "In-flight detection requests")
    _M_MODEL_LOADED = Gauge("runner_model_loaded", "1 when the model is loaded and warm")
    _M_FRAMES = Counter(
        "detection_frames_processed_total", "Video frames scored across all requests"
    )

    @app.middleware("http")
    async def _metrics_middleware(request, call_next):
        # Only instrument the work endpoint; health/options/metrics stay untracked.
        if request.url.path != "/v1/detections":
            return await call_next(request)
        _M_QUEUE.inc()
        start = _time.perf_counter()
        status = "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            _M_LATENCY.labels(CAPABILITY_NAME).observe(_time.perf_counter() - start)
            _M_REQUESTS.labels(CAPABILITY_NAME, status).inc()
            _M_QUEUE.dec()

    @app.get("/metrics")
    async def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

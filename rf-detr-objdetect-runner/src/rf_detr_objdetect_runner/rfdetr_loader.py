import base64
import binascii
import io
import logging
import os
import threading
import time
from typing import Optional, Union

import numpy as np

logger = logging.getLogger("rf-detr-objdetect-runner")

# Canonical MODEL_ID values → RF-DETR class names. The class instantiates with
# its own published default weights, which auto-download into the model cache
# (RF_HOME, pointed at MODEL_DIR) on first load.
MODEL_REGISTRY: dict[str, str] = {
    "rf-detr-nano": "RFDETRNano",
    "rf-detr-small": "RFDETRSmall",
    "rf-detr-medium": "RFDETRMedium",
    "rf-detr-large": "RFDETRLarge",
}


def _is_checkpoint_path(model_id: str) -> bool:
    return model_id.endswith((".pth", ".pt")) or os.sep in model_id


def decode_image_input(value: str) -> Union[str, "Image.Image"]:
    """Accept an http(s) URL (passed through to rfdetr, which fetches it), a
    data URL, or a raw base64-encoded image. Returns a URL string or a decoded
    PIL image in RGB order (rfdetr expects RGB)."""
    from PIL import Image

    v = value.strip()
    if v.startswith(("http://", "https://")):
        return v
    if v.startswith("data:"):
        # data:[<mime>][;base64],<payload>
        _, _, payload = v.partition(",")
        v = payload
    try:
        raw = base64.b64decode(v, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"image is neither a URL nor valid base64: {exc}") from exc
    return Image.open(io.BytesIO(raw)).convert("RGB")


def decode_video_to_path(value: str, tmp_dir: str) -> tuple[str, bool]:
    """Materialize a video input to a local file path for frame iteration.
    Returns (path, is_temp). http(s) URLs are downloaded to a temp file because
    rfdetr has no streaming-video API — we iterate frames ourselves with OpenCV."""
    v = value.strip()
    if v.startswith(("http://", "https://")):
        import urllib.request

        os.makedirs(tmp_dir, exist_ok=True)
        path = os.path.join(tmp_dir, f"input-{int(time.time() * 1000)}.bin")
        urllib.request.urlretrieve(v, path)  # noqa: S310 — broker-validated input
        return path, True
    if v.startswith("data:"):
        _, _, v = v.partition(",")
    try:
        raw = base64.b64decode(v, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"video is neither a URL nor valid base64: {exc}") from exc
    os.makedirs(tmp_dir, exist_ok=True)
    path = os.path.join(tmp_dir, f"input-{int(time.time() * 1000)}.bin")
    with open(path, "wb") as f:
        f.write(raw)
    return path, True


class RFDetrDetector:
    def __init__(self) -> None:
        self.model: Optional[object] = None
        self.model_id: Optional[str] = None
        self.device: str = "cpu"
        self.resolution: Optional[int] = None
        self.names: dict = {}
        self.lock = threading.Lock()

    def load(
        self,
        model_id: str,
        model_dir: str,
        device: str,
        optimize: bool = True,
        compile_model: bool = False,
        dtype: str = "float32",
    ) -> None:
        # RF-DETR caches weights under RF_HOME; align it with MODEL_DIR so a
        # pre-staged .pth in the volume is reused and downloads land there too.
        os.environ.setdefault("RF_HOME", model_dir)
        os.makedirs(model_dir, exist_ok=True)

        import rfdetr
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self.model_id = model_id
        self.device = device

        logger.info(f"Loading model: {model_id} (device={device}, RF_HOME={model_dir})")
        start = time.time()

        if _is_checkpoint_path(model_id):
            # A fine-tuned / custom checkpoint. Resolve against MODEL_DIR first.
            candidate = model_id if os.path.isabs(model_id) else os.path.join(model_dir, model_id)
            ckpt = candidate if os.path.isfile(candidate) else model_id
            self.model = rfdetr.RFDETR.from_checkpoint(ckpt, device=device)
        else:
            cls_name = MODEL_REGISTRY.get(model_id)
            if cls_name is None:
                raise ValueError(
                    f"unknown MODEL_ID {model_id!r}; expected one of "
                    f"{sorted(MODEL_REGISTRY)} or a path to a .pth/.pt checkpoint"
                )
            self.model = getattr(rfdetr, cls_name)(device=device)

        # Class names: prefer the model's own (covers fine-tuned checkpoints),
        # else fall back to the COCO id→name map the pretrained weights use.
        model_names = getattr(self.model, "class_names", None)
        if model_names:
            self.names = {i: n for i, n in enumerate(model_names)}
        else:
            self.names = dict(COCO_CLASSES)

        self.resolution = getattr(self.model.model, "resolution", None)
        logger.info(
            f"Model loaded in {time.time() - start:.1f}s — "
            f"resolution={self.resolution}, {len(self.names)} classes"
        )

        # Optimize + warmup so the first real request hits a hot model.
        # compile=False by default: torch.jit.trace deep-copies the model, a
        # transient VRAM spike that can OOM small cards. dtype="float16" roughly
        # halves model + activation memory (storage win on all CUDA cards; only
        # Ampere+ also gets a tensor-core speedup).
        warmup_start = time.time()
        with self.lock:
            if optimize:
                logger.info(
                    f"Optimizing for inference (compile={compile_model}, dtype={dtype})..."
                )
                try:
                    self.model.optimize_for_inference(compile=compile_model, dtype=dtype)
                except Exception as exc:  # optimization is best-effort
                    logger.warning(f"optimize_for_inference failed ({exc}); continuing unoptimized")
            logger.info("Running warmup inference...")
            res = self.resolution or 640
            blank = np.zeros((res, res, 3), dtype=np.uint8)
            self.model.predict(blank, threshold=0.5, include_source_image=False)
        logger.info(f"Warmup complete in {time.time() - warmup_start:.1f}s")

    def _shape(self, imgsz: Optional[int]) -> Optional[tuple[int, int]]:
        if imgsz and imgsz > 0:
            return (imgsz, imgsz)
        return None

    def _parse(self, detections, max_detections: Optional[int]) -> list[dict]:
        out: list[dict] = []
        class_names = None
        try:
            class_names = detections.data.get("class_name")
        except Exception:
            class_names = None

        xyxy = detections.xyxy
        confs = detections.confidence
        class_ids = detections.class_id
        n = 0 if xyxy is None else len(xyxy)
        for i in range(n):
            cls_id = int(class_ids[i]) if class_ids is not None else -1
            if class_names is not None and i < len(class_names):
                label = str(class_names[i])
            else:
                label = self.names.get(cls_id, str(cls_id))
            score = float(confs[i]) if confs is not None else 0.0
            out.append(
                {
                    "label": label,
                    "score": score,
                    "box": [round(float(c), 2) for c in xyxy[i].tolist()],
                }
            )
        out.sort(key=lambda d: d["score"], reverse=True)
        if max_detections is not None:
            out = out[:max_detections]
        return out

    def detect_image(
        self, image, conf: float, imgsz: Optional[int], max_detections: Optional[int]
    ) -> list[dict]:
        with self.lock:
            detections = self.model.predict(
                image,
                threshold=conf,
                shape=self._shape(imgsz),
                include_source_image=False,
            )
        return self._parse(detections, max_detections)

    def detect_video(
        self,
        source: str,
        conf: float,
        imgsz: Optional[int],
        max_detections: Optional[int],
        max_frames: int,
    ) -> list[dict]:
        """Iterate the video frame-by-frame with OpenCV. Returns one entry per
        frame: {index, timestamp, detections}. timestamp is None when fps is
        unknown. Stops after max_frames frames."""
        import cv2

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError("video could not be decoded")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        shape = self._shape(imgsz)
        frames: list[dict] = []
        try:
            index = 0
            with self.lock:
                while index < max_frames:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    detections = self.model.predict(
                        frame_rgb,
                        threshold=conf,
                        shape=shape,
                        include_source_image=False,
                    )
                    timestamp = round(index / fps, 3) if fps else None
                    frames.append(
                        {
                            "index": index,
                            "timestamp": timestamp,
                            "detections": self._parse(detections, max_detections),
                        }
                    )
                    index += 1
        finally:
            cap.release()
        return frames

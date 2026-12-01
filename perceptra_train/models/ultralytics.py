"""Ultralytics YOLO backend (detect / segment / obb). Requires ``pip install perceptra-train[ultralytics]``.

Masks are *not* requested at full resolution (``retina_masks=False``): we take the
low-resolution prototype masks and warp each instance's box window straight to its
original-resolution crop. This avoids an ``N x H x W`` float tensor on the device
(hundreds of MB on dense waste scenes) while giving the same result.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from perceptra_train.core.geometry import int_box, tighten
from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, Instances

logger = logging.getLogger(__name__)


def resolve_device(device: str | int | None) -> tuple[Any, bool]:
    """Return (device for ultralytics, is_cuda)."""
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        cuda = False
    if device in (None, "auto"):
        return (0 if cuda else "cpu"), cuda
    is_cuda = str(device) not in ("cpu", "mps") and cuda
    return device, is_cuda


@register("producer", "ultralytics")
class UltralyticsModel:
    """Any Ultralytics model checkpoint (``.pt``, ``.onnx``, ``.engine``, ...).

    Args:
        weights: Path to the checkpoint.
        conf: Confidence threshold.
        iou: NMS IoU threshold.
        imgsz: Inference size.
        device: "auto", "cpu", 0, "cuda:1", ...
        half: FP16 inference; "auto" enables it on CUDA.
        max_det: Max detections per image.
        agnostic_nms: Class-agnostic NMS.
        augment: Test-time augmentation.
        mask_threshold: Binarisation threshold of upsampled masks.
        retina_masks: let Ultralytics compute full-resolution masks (pixel-exact,
            ~0.97 -> 1.0 IoU vs. the default) at the cost of an N x H x W tensor on
            the device. The default warps low-resolution masks per instance.
    """

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int | list[int] = 640,
        device: str | int | None = "auto",
        half: bool | str = "auto",
        max_det: int = 300,
        agnostic_nms: bool = False,
        augment: bool = False,
        mask_threshold: float = 0.5,
        retina_masks: bool = False,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'ultralytics' backend needs: pip install 'perceptra-train[ultralytics]'"
            ) from e

        self.weights = Path(weights).expanduser()
        if not self.weights.exists():
            raise FileNotFoundError(f"weights not found: {self.weights}")
        self.model = YOLO(str(self.weights))
        self.task = {"segment": "segment"}.get(self.model.task, "detect")
        self.raw_task = self.model.task
        self.names: dict[int, str] = {int(k): v for k, v in self.model.names.items()}
        self.device, is_cuda = resolve_device(device)
        self.half = is_cuda if half == "auto" else bool(half)
        self.kwargs = dict(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            augment=augment,
            device=self.device,
            retina_masks=retina_masks,  # same crop path either way (identity warp when True)
            verbose=False,
        )
        if self.half:  # only pass when enabled: newer ultralytics warns on the key itself
            self.kwargs["half"] = True
        self.mask_threshold = mask_threshold
        logger.info(
            "Loaded %s (%s, classes=%s, device=%s, half=%s)",
            self.weights.name, self.raw_task, list(self.names.values()), self.device, self.half,
        )

    def predict(self, frames: Sequence[Frame]) -> list[Instances]:
        if not frames:
            return []
        results = self.model.predict([f.image for f in frames], **self.kwargs)
        return [self._convert(r, f.size) for r, f in zip(results, frames)]

    def _convert(self, r: Any, size: tuple[int, int]) -> Instances:
        det = r.obb if getattr(r, "obb", None) is not None else r.boxes
        if det is None or len(det) == 0:
            return Instances.empty(size, with_masks=self.task == "segment")
        boxes = det.xyxy.cpu().numpy().astype(np.float32)
        scores = det.conf.cpu().numpy().astype(np.float32)
        cls = det.cls.cpu().numpy().astype(np.int64)
        if self.task != "segment" or r.masks is None:
            return Instances(boxes, scores, cls, size)
        masks, origins = self._masks(r.masks.data, boxes, size)
        keep = np.array([m is not None for m in masks], dtype=bool)
        inst = Instances(boxes, scores, cls, size, masks=masks, origins=origins)
        return inst.select(keep)

    def _masks(self, data: Any, boxes: np.ndarray, size: tuple[int, int]):
        import torch

        H, W = size
        mh, mw = int(data.shape[1]), int(data.shape[2])
        gain = min(mh / H, mw / W)
        left = round((mw - W * gain) / 2 - 0.1)
        top = round((mh - H * gain) / 2 - 0.1)
        u8 = (data > 0.5).to(dtype=torch.uint8)
        masks: list[np.ndarray | None] = []
        origins = np.zeros((len(boxes), 2), np.int32)
        for i, b in enumerate(boxes):
            X0, Y0, X1, Y1 = int_box(b, size)
            if X1 <= X0 or Y1 <= Y0:
                masks.append(None)
                continue
            mx0 = max(0, int(np.floor(X0 * gain + left)) - 1)
            my0 = max(0, int(np.floor(Y0 * gain + top)) - 1)
            mx1 = min(mw, int(np.ceil(X1 * gain + left)) + 1)
            my1 = min(mh, int(np.ceil(Y1 * gain + top)) + 1)
            if mx1 <= mx0 or my1 <= my0:
                masks.append(None)
                continue
            win = u8[i, my0:my1, mx0:mx1].cpu().numpy().astype(np.float32)
            # destination pixel (u, v) of the crop -> source coords in the window
            M = np.array(
                [
                    [gain, 0, (X0 + 0.5) * gain + left - 0.5 - mx0],
                    [0, gain, (Y0 + 0.5) * gain + top - 0.5 - my0],
                ],
                dtype=np.float64,
            )
            crop = cv2.warpAffine(
                win, M, (X1 - X0, Y1 - Y0),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ) > self.mask_threshold
            t = tighten(crop, X0, Y0)
            if t is None:
                masks.append(None)
                continue
            masks.append(t[0])
            origins[i] = (t[1], t[2])
        return masks, origins

    def close(self) -> None:
        self.model = None


def inspect_model(weights: str | Path) -> dict[str, Any]:
    from ultralytics import YOLO

    m = YOLO(str(weights))
    return {"weights": str(weights), "task": m.task, "names": dict(m.names)}

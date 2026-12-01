"""Box -> mask refiners (Segment Anything).

Two backends:
  * ``ultralytics_sam``: SAM / MobileSAM / SAM2 through Ultralytics. The image is
    encoded **once** and all box prompts are decoded against the cached features
    (in chunks to bound memory).
  * ``perceptra_seg``: the perceptra-seg ``Segmentor`` (``segment_batch``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from perceptra_train.core.geometry import from_full
from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, Instances

logger = logging.getLogger(__name__)


class _BaseRefiner:
    """Shared logic: choose which instances to refine and merge scores."""

    def __init__(self, only_missing: bool = True, score_mode: str = "keep") -> None:
        if score_mode not in ("keep", "replace", "multiply"):
            raise ValueError("score_mode must be keep | replace | multiply")
        self.only_missing = only_missing
        self.score_mode = score_mode

    def _segment(self, frame: Frame, boxes: np.ndarray) -> list[tuple[np.ndarray, int, int, float] | None]:
        raise NotImplementedError

    def refine(self, frames: Sequence[Frame], instances: list[Instances]) -> list[Instances]:
        out = []
        for frame, inst in zip(frames, instances):
            if len(inst) == 0:
                out.append(inst)
                continue
            if self.only_missing and inst.masks is not None:
                todo = np.array([m is None for m in inst.masks])
            else:
                todo = np.ones(len(inst), dtype=bool)
            if not todo.any():
                out.append(inst)
                continue
            inst = inst.copy()
            if inst.masks is None:
                inst.masks = [None] * len(inst)
                inst.origins = np.zeros((len(inst), 2), np.int32)
            idx = np.flatnonzero(todo)
            results = self._segment(frame, inst.boxes[idx])
            for i, res in zip(idx, results):
                if res is None:
                    inst.masks[i] = None
                    continue
                crop, x0, y0, score = res
                inst.masks[i] = crop
                inst.origins[i] = (x0, y0)
                if self.score_mode == "replace":
                    inst.scores[i] = score
                elif self.score_mode == "multiply":
                    inst.scores[i] *= score
            out.append(inst)
        return out


@register("refiner", "ultralytics_sam")
class UltralyticsSAMRefiner(_BaseRefiner):
    """SAM / MobileSAM / SAM2 via Ultralytics (weights such as ``mobile_sam.pt``, ``sam2.1_b.pt``)."""

    def __init__(
        self,
        weights: str | Path = "mobile_sam.pt",
        imgsz: int = 1024,
        device: str | int | None = "auto",
        half: bool | str = "auto",
        chunk: int = 64,
        only_missing: bool = True,
        score_mode: str = "keep",
    ) -> None:
        super().__init__(only_missing, score_mode)
        from ultralytics import SAM

        from perceptra_train.models.ultralytics import resolve_device

        dev, is_cuda = resolve_device(device)
        predictor_cls = SAM(str(weights)).task_map["segment"]["predictor"]
        self.predictor = predictor_cls(
            overrides=dict(
                conf=0.0,  # keep (almost) every prompt's mask; mapped back via the prompt index
                task="segment",
                mode="predict",
                imgsz=imgsz,
                model=str(weights),
                device=dev,
                half=is_cuda if half == "auto" else bool(half),
                verbose=False,
                save=False,
            )
        )
        self.chunk = chunk

    def _segment(self, frame: Frame, boxes: np.ndarray):
        results: list[Any] = [None] * len(boxes)
        self.predictor.set_image(frame.image)
        try:
            for s in range(0, len(boxes), self.chunk):
                chunk = boxes[s : s + self.chunk]
                r = self.predictor(bboxes=chunk.tolist())[0]
                if r.masks is None:
                    continue
                data = r.masks.data
                prompt_idx = r.boxes.cls.cpu().numpy().astype(int)  # placeholder cls == prompt index
                conf = r.boxes.conf.cpu().numpy()
                for j, p in enumerate(prompt_idx):
                    m = data[j]
                    rows = m.any(dim=1).nonzero()
                    if rows.numel() == 0:
                        continue
                    cols = m.any(dim=0).nonzero()
                    y0, y1 = int(rows[0]), int(rows[-1]) + 1
                    x0, x1 = int(cols[0]), int(cols[-1]) + 1
                    crop = m[y0:y1, x0:x1].cpu().numpy().astype(bool)
                    results[s + p] = (crop, x0, y0, float(conf[j]))
        finally:
            self.predictor.reset_image()
        return results

    def close(self) -> None:
        self.predictor = None


@register("refiner", "perceptra_seg")
class PerceptraSegRefiner(_BaseRefiner):
    """perceptra-seg ``Segmentor`` (SAM v1/v2/v3, torch or onnx). Extra: ``[sam]``.

    All keyword arguments not listed are passed to ``Segmentor`` (model, backend,
    device, precision, checkpoint_path, ...).
    """

    def __init__(self, only_missing: bool = True, score_mode: str = "replace", **segmentor_kwargs: Any) -> None:
        super().__init__(only_missing, score_mode)
        try:
            from perceptra_seg import Segmentor
        except ImportError as e:  # pragma: no cover
            raise ImportError("The 'perceptra_seg' refiner needs: pip install 'perceptra-train[sam]'") from e
        cfg = {"model": "sam_v1", "backend": "torch", "device": "cuda", "precision": "fp16"}
        cfg.update(segmentor_kwargs)
        if cfg.get("device") == "auto":
            from perceptra_train.models.ultralytics import resolve_device

            cfg["device"] = "cuda" if resolve_device("auto")[1] else "cpu"
        if cfg.get("device") == "cpu":
            cfg["precision"] = "fp32"
        self.segmentor = Segmentor(**cfg)
        self.segmentor.warmup()

    def _segment(self, frame: Frame, boxes: np.ndarray):
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        h, w = frame.size
        int_boxes = [
            (int(max(0, b[0])), int(max(0, b[1])), int(min(w, b[2])), int(min(h, b[3]))) for b in boxes
        ]
        try:
            res = self.segmentor.segment_batch(rgb, boxes=int_boxes, output_formats=["numpy"])
        except Exception as e:  # fall back to per-box so one bad box does not kill the image
            logger.debug("segment_batch failed (%s); falling back to per-box", e)
            res = []
            for b in int_boxes:
                try:
                    res.append(self.segmentor.segment_from_box(rgb, box=b, output_formats=["numpy"]))
                except Exception:
                    res.append(None)
        out = []
        for r in res:
            if r is None or r.mask is None:
                out.append(None)
                continue
            t = from_full(r.mask)
            out.append(None if t is None else (t[0], t[1], t[2], float(r.score)))
        return out

    def close(self) -> None:
        if self.segmentor is not None:
            self.segmentor.close()
            self.segmentor = None

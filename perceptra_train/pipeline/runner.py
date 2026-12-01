"""Pipeline execution.

Concurrency model
-----------------
* decode pool (threads): ``cv2.imread`` releases the GIL; ``prefetch`` batches are
  decoded ahead of the model stage.
* main thread: batched model inference (GPU), filters.
* write pool (threads): polygonisation, label / mask / visualisation writing.
Every image is isolated: a failure is recorded in the manifest and the run goes on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from tqdm import tqdm

from perceptra_train.__version__ import __version__
from perceptra_train.core import geometry as G
from perceptra_train.core import registry
from perceptra_train.core.types import Frame, ImageRecord, ImageResult, Instances
from perceptra_train.filters.merge import nms
from perceptra_train.pipeline.builder import Pipeline, build_pipeline
from perceptra_train.pipeline.config import PipelineConfig
from perceptra_train.pipeline.manifest import (
    DONE_STATUSES,
    Manifest,
    aggregate,
    assign_split,
    in_shard,
    shard_tag,
)
from perceptra_train.writers.base import atomic_write_text, split_dir
from perceptra_train.writers.visualization import save_visualization

logger = logging.getLogger(__name__)


def load_image(record: ImageRecord) -> np.ndarray:
    img = cv2.imread(str(record.path), cv2.IMREAD_COLOR)  # BGR, EXIF orientation applied
    if img is None:
        raise OSError(f"cannot decode image {record.path}")
    return img


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    out = {"perceptra_train": __version__, "numpy": np.__version__, "opencv": cv2.__version__}
    for mod in ("torch", "ultralytics", "perceptra_seg"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


def _weights_in(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("weights", "checkpoint_path") and isinstance(v, str):
                yield v
            else:
                yield from _weights_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _weights_in(v)


def build_writers(out_dir: Path, meta: dict[str, Any], tag: str) -> list[Any]:
    writers = []
    for spec in meta["formats"]:
        spec = dict(spec)
        cls = registry.get("writer", spec.pop("type"))
        # run_meta files written before `layout` existed used images/{split}
        layout = meta.get("layout", "images_first")
        writers.append(cls(out_dir, meta["categories"], meta["task"], tag, layout=layout, **spec))
    return writers


class Runner:
    def __init__(self, pipeline: Pipeline) -> None:
        self.p = pipeline
        self.cfg: PipelineConfig = pipeline.config
        self.out = Path(self.cfg.output.dir).expanduser().resolve()
        self.task = self.cfg.output.task
        self.shard_i, self.shard_n = self.cfg.runtime.shard_index
        self.tag = shard_tag(self.shard_i, self.shard_n)
        self.categories = pipeline.categories

    # ------------------------------------------------------------- metadata
    def _meta(self) -> dict[str, Any]:
        cfg_dict = self.cfg.to_dict()
        hashes = {}
        for w in sorted(set(_weights_in(cfg_dict))):
            p = Path(w).expanduser()
            if p.is_file():
                hashes[w] = _sha256(p)
        return {
            "fingerprint": self.cfg.fingerprint(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task": self.task,
            "layout": self.cfg.output.layout,
            "categories": self.categories,
            "formats": [{"type": f.type, **f.params} for f in self.cfg.output.formats],
            "splits": list(self.cfg.output.split),
            "model_sha256": hashes,
            "versions": _versions(),
            "config": cfg_dict,
        }

    def _check_or_write_meta(self) -> None:
        meta_path = self.out / "run_meta.json"
        fp = self.cfg.fingerprint()
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old.get("fingerprint") != fp:
                raise RuntimeError(
                    f"{self.out} holds a dataset generated with a different configuration "
                    f"(fingerprint {old.get('fingerprint')} != {fp}). Use a new output.dir "
                    "or delete the old one."
                )
            if old.get("categories") != self.categories:
                raise RuntimeError("output categories changed since the previous run in this directory")
            return
        atomic_write_text(meta_path, json.dumps(self._meta(), indent=2))

    # ------------------------------------------------------------- records
    def _records(self) -> list[ImageRecord]:
        done: set[str] = set()
        if self.cfg.runtime.resume:
            done = {k for k, r in Manifest.load_all(self.out).items() if r["status"] in DONE_STATUSES}
        recs = [
            r for r in self.p.source
            if in_shard(r.key, self.shard_i, self.shard_n) and r.key not in done
        ]
        if done:
            logger.info("Resume: %d images already done, %d to process", len(done), len(recs))
        if self.cfg.runtime.limit is not None:
            recs = recs[: self.cfg.runtime.limit]
        return recs

    # ------------------------------------------------------------- stages
    def process(self, frames: list[Frame]) -> list[ImageResult]:
        """Run all model / filter stages on a batch."""
        cfg = self.cfg
        results = [
            ImageResult(f, assign_split(f.record.key, cfg.output.split, cfg.output.seed), Instances.empty(f.size))
            for f in frames
        ]
        active = list(range(len(frames)))

        # 1. image-level filters first: dropped images never reach the expensive models
        for flt in self.p.image_filters:
            if not active:
                break
            outs = flt.apply([frames[i] for i in active], [results[i].kept for i in active])
            for i, o in zip(active, outs):
                if o.overlay is not None and len(o.overlay):
                    results[i].overlays.append((flt.name, o.overlay))
                if o.drop_image:
                    results[i].dropped_by = flt.name
            active = [i for i in active if results[i].dropped_by is None]
        if not active:
            return results
        af = [frames[i] for i in active]

        # 2. producers
        per_image: list[list[Instances]] = [[] for _ in active]
        for prod in self.p.producers:
            for k, inst in enumerate(prod.predict(af)):
                per_image[k].append(inst)
                results[active[k]].raw_counts[prod.name] = len(inst)
        insts = [Instances.cat(parts, af[k].size) for k, parts in enumerate(per_image)]

        # 3. cross-producer de-duplication
        if cfg.merge is not None:
            for k, inst in enumerate(insts):
                keep = nms(inst, cfg.merge.iou, cfg.merge.class_agnostic, cfg.merge.use_masks)
                mask = np.zeros(len(inst), dtype=bool)
                mask[keep] = True
                if (~mask).any():
                    results[active[k]].removed.append(("merge", inst.select(~mask)))
                insts[k] = inst.select(mask)

        # 4. box -> mask refinement where masks are missing
        if self.p.refiner is not None:
            need = [k for k, inst in enumerate(insts) if len(inst) and not inst.has_masks]
            if need:
                refined = self.p.refiner.refine([af[k] for k in need], [insts[k] for k in need])
                for k, inst in zip(need, refined):
                    insts[k] = inst

        # 5. instance filters, in config order
        for flt in self.p.instance_filters:
            outs = flt.apply(af, insts)
            for k, o in enumerate(outs):
                insts[k] = o.kept
                if o.removed is not None and len(o.removed):
                    results[active[k]].removed.append((flt.name, o.removed))
                if o.overlay is not None and len(o.overlay):
                    results[active[k]].overlays.append((flt.name, o.overlay))

        # 6. task adaptation
        for k, inst in enumerate(insts):
            if self.task == "segment":
                has = np.array([inst.mask_at(i) is not None for i in range(len(inst))], dtype=bool)
                if (~has).any():
                    results[active[k]].removed.append(("no_mask", inst.select(~has)))
                    inst = inst.select(has)
            elif cfg.output.box_from_mask:
                inst = inst.copy()
                inst.boxes_from_masks()
            results[active[k]].kept = inst
        return results

    def _finish(self, res: ImageResult, writers: list[Any], visualize: bool) -> dict[str, Any]:
        """Runs in the write pool: polygons, image link, writers, visualisation."""
        rec = res.frame.record
        if res.dropped_by is None and self.task == "segment" and len(res.kept):
            polys = []
            for i in range(len(res.kept)):
                crop, x0, y0 = res.kept.mask_at(i)
                polys.append(
                    G.mask_to_polygons(crop, x0, y0, self.cfg.output.polygon_epsilon, self.cfg.output.min_polygon_area)
                )
            ok = np.array([len(p) > 0 for p in polys], dtype=bool)
            if (~ok).any():
                res.removed.append(("degenerate", res.kept.select(~ok)))
                res.kept = res.kept.select(ok)
                polys = [p for p, o in zip(polys, ok) if o]
            res.polygons = polys
        if res.dropped_by is None:
            self._link_image(rec, res.split)
            for w in writers:
                w.write(res)
        if visualize:
            save_visualization(res, self.categories, self.out / "visualizations")
        kept_per_class = Counter(self.categories[c] for c in res.kept.class_ids.tolist())
        return {
            "key": rec.key,
            "split": res.split,
            "status": "dropped" if res.dropped_by else "ok",
            "dropped_by": res.dropped_by,
            "raw": res.raw_counts,
            "kept": len(res.kept),
            "kept_per_class": dict(kept_per_class),
            "removed": res.removed_counts(),
        }

    def _link_image(self, rec: ImageRecord, split: str) -> None:
        mode = self.cfg.output.link_images
        if mode == "none":
            return
        dst = split_dir(self.out, split, "images", self.cfg.output.layout) / rec.flat_name
        if dst.exists() or dst.is_symlink():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = rec.path.resolve()
        try:
            if mode == "symlink":
                os.symlink(src, dst)
            elif mode == "hardlink":
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
        except FileExistsError:
            pass

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        rt = self.cfg.runtime
        self.out.mkdir(parents=True, exist_ok=True)
        self._check_or_write_meta()
        meta = json.loads((self.out / "run_meta.json").read_text())
        writers = build_writers(self.out, meta, self.tag)
        records = self._records()
        manifest = Manifest(self.out, self.tag)
        vis = self.cfg.output.visualize
        vis_budget = float("inf") if vis is True else int(vis or 0)
        counters = Counter()
        t0 = time.time()

        chunks = [records[i : i + rt.batch_size] for i in range(0, len(records), rt.batch_size)]
        bar = tqdm(total=len(records), desc="Generating", unit="img", dynamic_ncols=True)
        try:
            with ThreadPoolExecutor(rt.workers, thread_name_prefix="decode") as dec, ThreadPoolExecutor(
                rt.write_workers, thread_name_prefix="write"
            ) as wr:
                pending: deque = deque()
                inflight: deque[tuple[str, Future]] = deque()
                chunk_iter = iter(chunks)

                def submit_next() -> None:
                    chunk = next(chunk_iter, None)
                    if chunk is not None:
                        pending.append((chunk, [dec.submit(load_image, r) for r in chunk]))

                def drain(block_until: int) -> None:
                    while inflight and (len(inflight) > block_until or inflight[0][1].done()):
                        key, fut = inflight.popleft()
                        try:
                            rec = fut.result()
                        except Exception as e:  # noqa: BLE001
                            logger.warning("write failed for %s: %s", key, e)
                            rec = {"key": key, "status": "error", "error": f"write: {e}"}
                        manifest.append(rec)
                        counters[rec["status"]] += 1
                        counters["kept"] += rec.get("kept", 0)
                        counters["removed"] += sum(rec.get("removed", {}).values())
                        bar.update(1)
                        bar.set_postfix(
                            kept=counters["kept"], removed=counters["removed"],
                            dropped=counters["dropped"], err=counters["error"], refresh=False,
                        )

                for _ in range(rt.prefetch):
                    submit_next()
                while pending:
                    chunk, futs = pending.popleft()
                    submit_next()
                    frames = []
                    for rec, fut in zip(chunk, futs):
                        try:
                            frames.append(Frame(rec, fut.result()))
                        except Exception as e:  # noqa: BLE001
                            logger.warning("%s", e)
                            manifest.append({"key": rec.key, "status": "error", "error": f"decode: {e}"})
                            counters["error"] += 1
                            bar.update(1)
                    for res in self._process_safe(frames, manifest, counters, bar):
                        do_vis = vis_budget > 0
                        vis_budget -= int(do_vis)
                        inflight.append((res.frame.record.key, wr.submit(self._finish, res, writers, do_vis)))
                    drain(block_until=4 * rt.batch_size)
                drain(block_until=0)
        finally:
            bar.close()
            manifest.close()
            for w in writers:
                if hasattr(w, "close"):
                    w.close()

        logger.info("Processed %d images in %.1fs", len(records), time.time() - t0)
        if self.shard_n == 1:
            return finalize(self.out)
        logger.info(
            "Shard %d/%d done. After all shards finish run: perceptra-train finalize %s",
            self.shard_i, self.shard_n, self.out,
        )
        return aggregate({k: v for k, v in Manifest.load_all(self.out).items()})

    def _process_safe(self, frames: list[Frame], manifest: Manifest, counters: Counter, bar) -> list[ImageResult]:
        if not frames:
            return []
        try:
            return self.process(frames)
        except Exception as e:  # noqa: BLE001
            if len(frames) == 1:
                logger.warning("failed on %s: %s", frames[0].record.key, e, exc_info=logger.isEnabledFor(logging.DEBUG))
                manifest.append({"key": frames[0].record.key, "status": "error", "error": repr(e)})
                counters["error"] += 1
                bar.update(1)
                return []
            # isolate the failing image(s)
            out = []
            for f in frames:
                out.extend(self._process_safe([f], manifest, counters, bar))
            return out


def finalize(out_dir: str | Path) -> dict[str, Any]:
    """Merge partial outputs (shards / resumed runs) and write stats.json."""
    out = Path(out_dir).expanduser().resolve()
    meta = json.loads((out / "run_meta.json").read_text())
    for w in build_writers(out, meta, ""):
        w.finalize(meta["splits"])
    stats = aggregate(Manifest.load_all(out))
    atomic_write_text(out / "stats.json", json.dumps(stats, indent=2))
    log_stats(stats)
    return stats


def log_stats(stats: dict[str, Any]) -> None:
    im, ins = stats["images"], stats["instances"]
    logger.info("=" * 60)
    logger.info("images   total=%d ok=%d dropped=%d errors=%d empty=%d",
                im["total"], im["ok"], im["dropped"], im["errors"], im["without_instances"])
    if im["dropped_by"]:
        logger.info("dropped by: %s", im["dropped_by"])
    logger.info("instances raw=%s kept=%d", ins["raw_per_producer"], ins["kept"])
    if ins["removed_by"]:
        logger.info("removed by: %s", ins["removed_by"])
    logger.info("per class: %s", ins["kept_per_class"])
    logger.info("=" * 60)


def run_pipeline(config: PipelineConfig | str | Path, **overrides: Any) -> dict[str, Any]:
    """Build and run a pipeline from a config object or YAML path."""
    if not isinstance(config, PipelineConfig):
        config = PipelineConfig.from_yaml(config, overrides)
    elif overrides:
        raise ValueError("overrides are only supported with a YAML path")
    pipeline = build_pipeline(config)
    try:
        return Runner(pipeline).run()
    finally:
        pipeline.close()

"""Append-only per-image manifest (resume, sharding, stats)."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any

DONE_STATUSES = ("ok", "dropped")


def shard_tag(index: int, count: int) -> str:
    return "" if count == 1 else f".shard{index}of{count}"


def in_shard(key: str, index: int, count: int) -> bool:
    if count == 1:
        return True
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % count == index


def assign_split(key: str, splits: dict[str, float], seed: int) -> str:
    """Deterministic, stable across resumes and shards."""
    u = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    names = list(splits)
    for name in names:
        acc += splits[name]
        if u <= acc:
            return name
    return names[-1]


class Manifest:
    def __init__(self, out_dir: Path, tag: str = "") -> None:
        self.path = Path(out_dir) / f"manifest{tag}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(self.path, "a")

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()

    @staticmethod
    def load_all(out_dir: Path) -> dict[str, dict[str, Any]]:
        """Latest record per image key over every manifest file (all shards / runs)."""
        latest: dict[str, dict[str, Any]] = {}
        for p in sorted(Path(out_dir).glob("manifest*.jsonl")):
            with open(p) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # truncated last line after a crash
                    latest[rec["key"]] = rec
        return latest


def aggregate(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    status = Counter(r["status"] for r in records.values())
    splits = Counter(r.get("split") for r in records.values() if r["status"] == "ok")
    dropped_by = Counter(r.get("dropped_by") for r in records.values() if r["status"] == "dropped")
    raw, removed, per_class = Counter(), Counter(), Counter()
    kept = 0
    empty = 0
    for r in records.values():
        raw.update(r.get("raw", {}))
        if r["status"] != "ok":
            continue
        removed.update(r.get("removed", {}))
        per_class.update(r.get("kept_per_class", {}))
        kept += r.get("kept", 0)
        empty += int(r.get("kept", 0) == 0)
    return {
        "images": {
            "total": len(records),
            "ok": status.get("ok", 0),
            "dropped": status.get("dropped", 0),
            "errors": status.get("error", 0),
            "without_instances": empty,
            "per_split": dict(splits),
            "dropped_by": dict(dropped_by),
        },
        "instances": {
            "raw_per_producer": dict(raw),
            "kept": kept,
            "removed_by": dict(removed),
            "kept_per_class": dict(per_class),
        },
    }

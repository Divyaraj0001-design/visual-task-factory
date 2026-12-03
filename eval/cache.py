"""Disk cache keyed by model + image hash + question (+ prompt version, blind flag).
Only successful responses are cached, so errors are retried on the next run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional


def image_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_key(model: str, img_hash: str, question: str, prompt_version: str, blind: bool) -> str:
    raw = "|".join([model, img_hash if not blind else "BLIND", question, prompt_version, str(blind)])
    return hashlib.sha256(raw.encode()).hexdigest()


class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[dict]:
        p = self._p(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def set(self, key: str, value: dict) -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(p)

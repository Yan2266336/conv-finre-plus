"""Content-addressed cache so long generation runs can resume (spec §5.5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict


def content_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ContentCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0

    def _path_for(self, key: str) -> Path:
        return self.root / f"{key.replace(':', '_')}.json"

    def get_or_compute(
        self, key_parts: Dict[str, Any], compute: Callable[[], str]
    ) -> str:
        key = content_hash(key_parts)
        path = self._path_for(key)
        if path.is_file():
            self._hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["value"]

        value = compute()
        self._misses += 1
        path.write_text(
            json.dumps({"key_parts": key_parts, "value": value},
                       ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return value

    def stats(self) -> Dict[str, int]:
        return {"hits": self._hits, "misses": self._misses}

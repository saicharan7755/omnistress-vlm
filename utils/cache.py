"""
OmniStress-VLM :: utils.cache
=============================

Pre-baked benchmark results for safe demos.

:class:`DemoCache` is a small JSON-backed store mapping
``model::generator::L<level>::<question-hash>`` → a previously computed
:class:`~evaluator.schemas.EvaluationRecord` dump.  The runner consults it
before every live API call, so:

* ``--demo`` runs are **instant and offline** (no credits, no network),
* a live run that fails (timeout / rate-limit / missing key) degrades to a
  cached answer instead of dying mid-presentation,
* successful live calls are written back, so the cache grows richer over
  time.

The file is written atomically (``.tmp`` → ``rename``) to survive crashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional


class DemoCache:
    """JSON cache of pre-evaluated (model × task) results."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._data: Dict[str, Any] = {}
        self._dirty = False
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def make_key(model: str, generator: str, stress_level: int,
                 question: str) -> str:
        h = hashlib.sha1(f"{model}|{generator}|{stress_level}|{question}"
                         .encode()).hexdigest()[:16]
        return f"{model}::{generator}::L{stress_level}::{h}"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        v = self._data.get(key)
        return dict(v) if isinstance(v, dict) else None

    def put(self, key: str, value: Dict[str, Any]) -> None:
        self._data[key] = value
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=1, sort_keys=True))
            tmp.replace(self.path)
            self._dirty = False
        except OSError:
            pass


__all__ = ["DemoCache"]

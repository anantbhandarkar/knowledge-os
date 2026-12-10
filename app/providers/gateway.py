"""Model gateway: ordered model fallback plus an exact-match response cache.

The gateway wraps several generators and looks like one generator to the rest of
the engine. It tries the models in order. If a model raises an error or takes
longer than the timeout, the gateway logs a warning and moves to the next model.
If every model fails, it raises GatewayError and lists each model and its error.

Good practice is to put the extractive generator last when the runtime builds
the list. The extractive generator only copies sentences from the evidence and
never calls a network service, so it cannot fail from an outage and it cannot
invent facts. Its answer is grounded by construction. The user then always gets
a safe answer, even when every hosted model is down.

The prompt cache is separate from the semantic cache in app/cache.py. It matches
exactly: the key is a hash of the call kind, the query and the evidence
(chunk id and text). Each entry has a time to live, and the least recently used
entry is dropped when the cache is full. Failures are never cached.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Sequence
from typing import Any

from app.models import Evidence
from app.providers.base import Generator

logger = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    """Raised when every model in the gateway failed."""


class PromptCache:
    """Exact-match cache with per-entry TTL and LRU eviction."""

    def __init__(
        self,
        *,
        ttl_s: float = 3600.0,
        max_entries: int = 1024,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._now = now
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(kind: str, query: str, evidence: Sequence[Evidence]) -> str:
        payload = json.dumps(
            [kind, query, [[e.chunk_id, e.text] for e in evidence]],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, value = entry
        if self._now() >= expires_at:
            del self._data[key]
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        self._data[key] = (self._now() + self.ttl_s, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class ModelGateway:
    """A Generator that tries several Generators in order and caches results."""

    def __init__(
        self,
        models: Sequence[Generator],
        *,
        timeout_s: float = 30.0,
        cache: PromptCache | None = None,
    ) -> None:
        if not models:
            raise ValueError("ModelGateway needs at least one model")
        self._models = list(models)
        self._timeout_s = timeout_s
        self._cache = cache
        self.name = "gateway(" + ",".join(m.name for m in self._models) + ")"
        self.last_served_by: str | None = None
        self.stats: dict[str, int] = {
            "cache_hits": 0,
            "cache_misses": 0,
            "fallbacks": 0,
            "failures": 0,
        }

    async def generate(self, query: str, evidence: Sequence[Evidence]) -> str:
        result: str = await self._call("generate", query, evidence)
        return result

    async def judge_grounding(
        self, query: str, evidence: Sequence[Evidence]
    ) -> tuple[float, bool]:
        score, flag = await self._call("judge", query, evidence)
        return (score, flag)

    async def _call(self, kind: str, query: str, evidence: Sequence[Evidence]) -> Any:
        key: str | None = None
        if self._cache is not None:
            key = self._cache.key(kind, query, evidence)
            cached = self._cache.get(key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                self.last_served_by = "cache"
                return cached
            self.stats["cache_misses"] += 1

        errors: list[str] = []
        for index, model in enumerate(self._models):
            try:
                coro: Coroutine[Any, Any, Any]
                if kind == "generate":
                    coro = model.generate(query, evidence)
                else:
                    coro = model.judge_grounding(query, evidence)
                result = await asyncio.wait_for(coro, self._timeout_s)
            except Exception as exc:  # noqa: BLE001 - any failure, including timeout, means fall back
                detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                errors.append(f"{model.name}: {detail}")
                logger.warning("model %s failed (%s); trying next", model.name, detail)
                continue
            self.last_served_by = model.name
            if index > 0:
                self.stats["fallbacks"] += 1
            if self._cache is not None and key is not None:
                self._cache.set(key, result)
            return result

        self.stats["failures"] += 1
        raise GatewayError("all models failed: " + "; ".join(errors))

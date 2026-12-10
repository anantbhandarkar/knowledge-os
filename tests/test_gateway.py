"""Offline tests for the model gateway: fallback, timeout, cache, TTL, LRU."""

from __future__ import annotations

import asyncio

import pytest

from app.models import Evidence
from app.providers.gateway import GatewayError, ModelGateway, PromptCache


def ev(chunk_id: str = "c1", text: str = "alpha beta.") -> Evidence:
    return Evidence(chunk_id=chunk_id, doc_title="Doc", text=text, rerank_score=0.9)


class Stub:
    def __init__(self, name: str, answer: str = "ok", *, fail: bool = False, delay: float = 0.0):
        self.name = name
        self.answer = answer
        self.fail = fail
        self.delay = delay
        self.calls = 0

    async def generate(self, query, evidence):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        return self.answer

    async def judge_grounding(self, query, evidence):
        self.calls += 1
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        return (0.8, False)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_requires_a_model():
    with pytest.raises(ValueError):
        ModelGateway([])


async def test_primary_raises_secondary_answers():
    p, s = Stub("p", fail=True), Stub("s", "from-s")
    gw = ModelGateway([p, s])
    assert await gw.generate("q", [ev()]) == "from-s"
    assert gw.last_served_by == "s"
    assert gw.stats["fallbacks"] == 1
    assert gw.name == "gateway(p,s)"


async def test_primary_timeout_falls_back():
    p, s = Stub("p", delay=1.0), Stub("s", "from-s")
    gw = ModelGateway([p, s], timeout_s=0.05)
    assert await gw.generate("q", [ev()]) == "from-s"
    assert gw.last_served_by == "s"


async def test_same_prompt_is_cached():
    p = Stub("p", "a")
    gw = ModelGateway([p], cache=PromptCache())
    assert await gw.generate("q", [ev()]) == "a"
    assert await gw.generate("q", [ev()]) == "a"
    assert p.calls == 1
    assert gw.stats["cache_hits"] == 1
    assert gw.stats["cache_misses"] == 1


async def test_different_evidence_misses():
    p = Stub("p", "a")
    gw = ModelGateway([p], cache=PromptCache())
    await gw.generate("q", [ev(text="one")])
    await gw.generate("q", [ev(text="two")])
    assert p.calls == 2
    assert gw.stats["cache_hits"] == 0


async def test_judge_cached_separately_from_generate():
    p = Stub("p", "a")
    gw = ModelGateway([p], cache=PromptCache())
    await gw.generate("q", [ev()])
    assert await gw.judge_grounding("q", [ev()]) == (0.8, False)
    assert await gw.judge_grounding("q", [ev()]) == (0.8, False)
    assert p.calls == 2


async def test_ttl_expiry():
    clock = Clock()
    p = Stub("p", "a")
    gw = ModelGateway([p], cache=PromptCache(ttl_s=10, now=clock))
    await gw.generate("q", [ev()])
    clock.t = 9.0
    await gw.generate("q", [ev()])
    assert p.calls == 1
    clock.t = 11.0
    await gw.generate("q", [ev()])
    assert p.calls == 2


async def test_all_models_fail():
    gw = ModelGateway([Stub("p", fail=True), Stub("s", fail=True)])
    with pytest.raises(GatewayError) as info:
        await gw.generate("q", [ev()])
    assert "p" in str(info.value) and "s down" in str(info.value)
    assert gw.stats["failures"] == 1


def test_lru_eviction():
    cache = PromptCache(max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # a is now most recent
    cache.set("c", 3)  # evicts b
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert len(cache) == 2


async def test_failure_is_not_cached():
    p = Stub("p", "a", fail=True)
    gw = ModelGateway([p], cache=PromptCache())
    with pytest.raises(GatewayError):
        await gw.generate("q", [ev()])
    p.fail = False
    assert await gw.generate("q", [ev()]) == "a"
    assert p.calls == 2

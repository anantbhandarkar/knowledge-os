"""The runtime's gateway chain: a down LLM falls back to the extractive floor."""

from __future__ import annotations

import pytest

from app.models import Evidence
from app.providers.gateway import GatewayError
from app.runtime import build_gateway

EV = [Evidence(
    chunk_id="c1", doc_title="Policy", text="Audit logs are retained for 2 years.",
    rerank_score=0.9,
)]


class _DownLLM:
    name = "down-llm"

    async def generate(self, query, evidence):
        raise ConnectionError("503 from provider")

    async def judge_grounding(self, query, evidence):
        raise ConnectionError("503 from provider")


async def test_down_llm_falls_back_to_extractive_floor() -> None:
    gw = build_gateway(_DownLLM())
    answer = await gw.generate("How long are audit logs retained?", EV)
    assert "2 years" in answer and "[Policy]" in answer  # quoted from evidence, cited
    assert gw.last_served_by == "offline-extractive"  # type: ignore[attr-defined]


async def test_floor_disabled_fails_loudly() -> None:
    gw = build_gateway(_DownLLM(), extractive_floor=False)
    with pytest.raises(GatewayError, match="down-llm"):
        await gw.generate("How long are audit logs retained?", EV)

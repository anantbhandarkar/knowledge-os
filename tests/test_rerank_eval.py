"""The reranker A/B harness runs offline and scores the golden set consistently."""

from __future__ import annotations

from app import runtime
from app.evals.compare_rerank import compare
from app.evals.golden import GOLDEN
from app.providers.offline import LexicalReranker


async def test_compare_harness_offline() -> None:
    store, reranker = runtime.STORE, runtime.RERANKER
    report = await compare([LexicalReranker()])
    run = report["runs"][0]
    assert run["n"] == len(GOLDEN)
    assert run["grounded_answer_rate"] == round(run["hits"] / run["n"], 4)
    # The unanswerable item must abstain, never fabricate.
    last = run["items"][-1]
    assert last["decision"] == "abstain" and last["hit"]
    # The harness restores the runtime it borrowed.
    assert runtime.STORE is store and runtime.RERANKER is reranker

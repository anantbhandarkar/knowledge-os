"""Model registry: every run is recorded; promotion needs a golden-gate pass."""

from __future__ import annotations

import pytest

from app.evals.registry import EvalRun, PromotionRefused, Registry, golden_gate


def _run(hits: int, abstain_correct: int = 1, reranker: str = "r") -> EvalRun:
    return EvalRun(
        generator="g", prompt_version="p1", reranker=reranker, embedder="e",
        hits=hits, n=6, abstain_expected=1, abstain_correct=abstain_correct,
    )


def test_records_are_append_only_and_versioned(tmp_path) -> None:
    reg = Registry(tmp_path)
    a, b = reg.record(_run(3)), reg.record(_run(4, reranker="ce"))
    assert [r.run_id for r in reg.runs()] == [a.run_id, b.run_id]
    assert a.run_id != b.run_id and reg.get(b.run_id).prompt_version == "p1"


def test_promote_first_passing_run(tmp_path) -> None:
    reg = Registry(tmp_path)
    run = reg.record(_run(3))
    reg.promote(run.run_id)
    champ = reg.champion()
    assert champ is not None and champ.run_id == run.run_id


def test_refuses_unsafe_run_even_with_high_rate(tmp_path) -> None:
    reg = Registry(tmp_path)
    run = reg.record(_run(5, abstain_correct=0))
    with pytest.raises(PromotionRefused, match="safety"):
        reg.promote(run.run_id)
    assert reg.champion() is None


def test_refuses_regression_against_champion(tmp_path) -> None:
    reg = Registry(tmp_path)
    reg.promote(reg.record(_run(4)).run_id)
    worse = reg.record(_run(3))
    with pytest.raises(PromotionRefused, match="regression"):
        reg.promote(worse.run_id)
    champ = reg.champion()
    assert champ is not None and champ.hits == 4


def test_refuses_below_floor() -> None:
    assert any("floor" in r for r in golden_gate(_run(2), None, min_rate=0.5))
    assert golden_gate(_run(3), None, min_rate=0.5) == []

"""Cross-encoder reranker tests — offline, no model download.

A tiny randomly initialised BERT (built from a config + a 30-word vocab in tmp_path)
runs the same PyTorch code path as the real ms-marco model. Weights are random, so
these tests check the contract (shape, [0,1] range, ordering, top_n), not quality.
Quality is measured by app/evals/compare_rerank.py on the golden set.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.providers.cross_encoder import CrossEncoderReranker

WORDS = [
    "audit", "logs", "are", "retained", "for", "two", "years", "backup", "tokens",
    "expire", "after", "hours", "contractor", "jwt", "pizza", "lunch", "menu",
    "how", "long", "what", "is", "the", "policy",
]


def _tiny(tmp_path, num_labels: int = 1):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tok = transformers.BertTokenizer(str(vocab))
    torch.manual_seed(0)
    cfg = transformers.BertConfig(
        vocab_size=len(WORDS) + 5, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, num_labels=num_labels,
    )
    model = transformers.BertForSequenceClassification(cfg)
    return CrossEncoderReranker("tiny-offline", model=model, tokenizer=tok, batch_size=2)


DOCS = ["audit logs are retained for two years", "pizza lunch menu", "tokens expire after hours"]


async def test_rerank_contract(tmp_path) -> None:
    rr = _tiny(tmp_path)
    ranked = await rr.rerank("how long are audit logs retained", DOCS, top_n=2)
    assert len(ranked) == 2
    assert all(0 <= i < len(DOCS) for i, _ in ranked)
    assert all(0.0 <= s <= 1.0 for _, s in ranked)
    assert ranked[0][1] >= ranked[1][1]


async def test_rerank_order_matches_scores_across_batches(tmp_path) -> None:
    rr = _tiny(tmp_path)  # batch_size=2 -> 3 docs span two batches
    scores = rr.score("audit logs", DOCS)
    ranked = await rr.rerank("audit logs", DOCS, top_n=3)
    assert [i for i, _ in ranked] == sorted(range(3), key=lambda i: scores[i], reverse=True)
    assert scores == rr.score("audit logs", DOCS)  # deterministic in eval mode


async def test_empty_docs(tmp_path) -> None:
    assert await _tiny(tmp_path).rerank("q", [], top_n=5) == []


def test_rejects_multi_label_model(tmp_path) -> None:
    with pytest.raises(ValueError, match="1-label"):
        _tiny(tmp_path, num_labels=2).score("audit logs", DOCS)

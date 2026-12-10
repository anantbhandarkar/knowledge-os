"""Hugging Face cross-encoder reranker (PyTorch). Optional: install the `rerank` extra.

A cross-encoder reads the query and one passage together in a single forward pass
and outputs one relevance logit. That is slower than comparing two embeddings, but
it is much better at judging "does this passage answer this question", which is why
it runs only on the ~40 fused candidates, never on the whole corpus.

The verification gate (app/verify.py) reads the top rerank score as
`retrieval_confidence` in [0, 1], so raw logits are passed through a sigmoid.

torch / transformers are imported lazily: the default offline install never needs
them, and `runtime.RERANKER` stays the LexicalReranker unless KOS_RERANKER=cross-encoder.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Rerank passages with a sequence-classification model (1 output label)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        import torch  # noqa: F401  (fail early with a clear ImportError)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = f"hf-cross-encoder:{model_name}"
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        # model/tokenizer can be injected (tests build a tiny offline model).
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(model_name)
        self._materialize()
        self.model.to(device)
        self.model.eval()

    def _materialize(self) -> None:
        """Copy weights into process memory instead of reading the memory-mapped file.

        Found the hard way: on a macOS machine whose Hugging Face cache sits in a
        deduplicated blob store, reading mmap-backed safetensors weights gave NaN
        logits and then a SIGBUS in nn.Linear, although the file's sha256 matched.
        A 90 MB copy is cheap and makes scoring independent of the cache filesystem.
        """
        import torch

        with torch.no_grad():
            for p in self.model.parameters():
                p.data = p.data.clone()
            for b in self.model.buffers():
                b.data = b.data.clone()

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Return one sigmoid relevance score in [0, 1] per doc, in input order."""
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(docs), self.batch_size):
                batch = list(docs[start : start + self.batch_size])
                enc = self.tokenizer(
                    [query] * len(batch), batch,
                    padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                if logits.shape[-1] != 1:
                    raise ValueError(
                        f"expected a 1-label cross-encoder, got {logits.shape[-1]} labels"
                    )
                scores.extend(torch.sigmoid(logits[:, 0]).tolist())
        return scores

    async def rerank(
        self, query: str, docs: Sequence[str], *, top_n: int
    ) -> list[tuple[int, float]]:
        if not docs:
            return []
        # Run the forward pass off the event loop so other requests keep moving.
        scores = await asyncio.to_thread(self.score, query, docs)
        ranked = sorted(enumerate(scores), key=lambda t: t[1], reverse=True)
        return [(i, round(s, 4)) for i, s in ranked[:top_n]]

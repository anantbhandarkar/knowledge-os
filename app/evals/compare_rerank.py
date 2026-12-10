"""Reranker A/B eval: golden-set grounded-answer rate with and without the cross-encoder.

    python -m app.evals.compare_rerank --out evals/results/rerank_compare.json

For each reranker it seeds a fresh in-memory store with the bundled demo corpus,
runs the golden set through the compiled graph (app/evals/run.py), and records the
grounded-answer rate = hits / n. A hit needs BOTH the expected fact in the answer
AND the expected gate decision (pass, or abstain on the unanswerable item).

The numbers are whatever the run produces. Nothing here is tuned to make a reranker
look better; the golden set and the gate thresholds are the existing ones.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import platform
import time
from typing import Any

from app import runtime
from app.providers.base import Reranker

CORPUS_DIR = pathlib.Path(__file__).resolve().parents[2] / "demo" / "corpus"


async def eval_with_reranker(reranker: Reranker) -> dict[str, Any]:
    """Run the golden set with `reranker` on a freshly seeded in-memory store."""
    from app.evals.run import run_eval
    from app.ingest import ingest_text
    from app.vectorstore.memory import InMemoryVectorStore

    saved_store, saved_reranker = runtime.STORE, runtime.RERANKER
    runtime.STORE, runtime.RERANKER = InMemoryVectorStore(), reranker
    try:
        for md in sorted(CORPUS_DIR.glob("*.md")):
            await ingest_text(md.read_text(), doc_title=md.stem, tenant_id="default")
        t0 = time.perf_counter()
        result = await run_eval()
        elapsed = time.perf_counter() - t0
    finally:
        runtime.STORE, runtime.RERANKER = saved_store, saved_reranker
    return {
        "reranker": reranker.name,
        "hits": result["hits"],
        "n": result["n"],
        "grounded_answer_rate": round(result["hits"] / result["n"], 4),
        "eval_seconds": round(elapsed, 2),
        "items": [
            {k: item[k] for k in ("query", "hit", "decision")} for item in result["items"]
        ],
    }


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for mod in ("torch", "transformers"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return out


async def compare(rerankers: list[Reranker]) -> dict[str, Any]:
    runs = [await eval_with_reranker(r) for r in rerankers]
    return {
        "versions": _versions(),
        "generator": runtime.GENERATOR.name,
        "embedder": runtime.EMBEDDER.name,
        "corpus_docs": len(list(CORPUS_DIR.glob("*.md"))),
        "python": platform.python_version(),
        "runs": runs,
    }


def main() -> None:
    from app.providers.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker
    from app.providers.offline import LexicalReranker

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    report = asyncio.run(compare([LexicalReranker(), CrossEncoderReranker(args.model)]))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

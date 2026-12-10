"""Runtime registry — the active store + providers, wired from env.

Defaults are fully offline (no keys, no DB). Flip with env, no pipeline changes:
    KOS_MODE=api          -> real LLM generation via OpenRouter
    VECTOR_STORE=pgvector -> PostgreSQL + pgvector (production default)
    VECTOR_STORE=turbovec -> two-step quantized scale-out
    KOS_RERANKER=cross-encoder -> Hugging Face cross-encoder (PyTorch) reranking
Stores that need async init expose .setup()/.close(), called by the API lifespan.
"""

from __future__ import annotations

import os

from app.providers.base import Generator, Reranker
from app.providers.offline import ExtractiveGenerator, HashEmbedder, LexicalReranker
from app.vectorstore.base import VectorStore
from app.vectorstore.memory import InMemoryVectorStore

MODE = os.getenv("KOS_MODE", "offline")
PROVIDER = os.getenv("KOS_PROVIDER", "openrouter")  # openrouter | deepseek
VECTOR_STORE = os.getenv("VECTOR_STORE", "memory")
MODEL = os.getenv("KOS_MODEL", "")  # provider-specific default applied below
DSN = os.getenv("DATABASE_URL", "postgresql://kos:kos@localhost:5432/knowledge_os")

_DEFAULT_MODEL = {
    "openrouter": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "deepseek": "deepseek-chat",
}

# Embedding + reranking stay offline/deterministic by default (swap as needed).
EMBEDDER = HashEmbedder()
RERANKER: Reranker
if os.getenv("KOS_RERANKER", "lexical") == "cross-encoder":
    # Hugging Face cross-encoder on PyTorch (needs the `rerank` extra + model download).
    from app.providers.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker
    RERANKER = CrossEncoderReranker(os.getenv("KOS_RERANK_MODEL", DEFAULT_MODEL))
else:
    RERANKER = LexicalReranker()

def _llm(provider: str, model: str) -> Generator:
    model = model or _DEFAULT_MODEL.get(provider, "")
    if provider == "deepseek":
        from app.providers.deepseek import DeepSeekGenerator
        return DeepSeekGenerator(model)
    from app.providers.openrouter import OpenRouterGenerator
    return OpenRouterGenerator(model)


def build_gateway(
    primary: Generator, fallback: Generator | None = None, *,
    extractive_floor: bool = True, timeout_s: float = 30.0,
) -> Generator:
    """Primary LLM -> optional second LLM -> extractive floor, behind one prompt cache.

    The extractive floor never calls a network and only quotes evidence, so when
    every hosted model is down or slow the user still gets a grounded answer.
    """
    from app.providers.gateway import ModelGateway, PromptCache

    chain = [primary] + ([fallback] if fallback else [])
    if extractive_floor:
        chain.append(ExtractiveGenerator())
    return ModelGateway(chain, timeout_s=timeout_s, cache=PromptCache())


GENERATOR: Generator
if MODE == "api":
    # KOS_FALLBACK_PROVIDER / KOS_FALLBACK_MODEL add a second LLM; set
    # KOS_EXTRACTIVE_FLOOR=0 to fail loudly instead of falling back to extraction.
    _fb_provider = os.getenv("KOS_FALLBACK_PROVIDER", "")
    _fb_model = os.getenv("KOS_FALLBACK_MODEL", "")
    GENERATOR = build_gateway(
        _llm(PROVIDER, MODEL),
        _llm(_fb_provider or PROVIDER, _fb_model) if (_fb_provider or _fb_model) else None,
        extractive_floor=os.getenv("KOS_EXTRACTIVE_FLOOR", "1") != "0",
        timeout_s=float(os.getenv("KOS_MODEL_TIMEOUT_S", "30")),
    )
else:
    GENERATOR = ExtractiveGenerator()

STORE: VectorStore
if VECTOR_STORE == "pgvector":
    from app.vectorstore.pgvector import PgVectorStore
    STORE = PgVectorStore(DSN, dim=EMBEDDER.dim)
elif VECTOR_STORE == "turbovec":
    from app.vectorstore.turbovec import TurboVecStore
    STORE = TurboVecStore(DSN, dim=EMBEDDER.dim)
else:
    STORE = InMemoryVectorStore()

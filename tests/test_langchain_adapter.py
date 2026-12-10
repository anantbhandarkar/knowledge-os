"""Offline tests for the LangChain retriever adapter."""

import asyncio

import pytest

pytest.importorskip("langchain_core")

from langchain_core.documents import Document

from app import runtime
from app.adapters.langchain import KnowledgeOSRetriever
from app.ingest import ingest_text

CORPUS = """# Platform Security Policy v3.2

## Token Management
Standard employee tokens expire after 8 hours. Contractor accounts are issued JWT
tokens with a 4-hour TTL, reflecting their reduced trust level.
"""

ACME = """# Acme Handbook

## Tokens
Acme contractor JWT tokens expire after 2 days.
"""

GLOBEX = """# Globex Secrets

## Tokens
Globex contractor JWT tokens expire after 9 days.
"""


async def _seed() -> None:
    await ingest_text(CORPUS, doc_title="Platform Security Policy v3.2")


@pytest.fixture(autouse=True)
def _fresh_store():
    runtime.STORE = type(runtime.STORE)()  # fresh store per test


async def test_ainvoke_returns_documents():
    await _seed()
    docs = await KnowledgeOSRetriever().ainvoke("JWT expiry for contractor accounts")
    assert docs and all(isinstance(d, Document) for d in docs)
    assert docs[0].metadata["doc_title"]
    assert "4-hour" in docs[0].page_content


async def test_results_at_most_k():
    await _seed()
    docs = await KnowledgeOSRetriever(k=1).ainvoke("JWT expiry for contractor accounts")
    assert len(docs) == 1


async def test_acl_isolation_between_tenants():
    await ingest_text(ACME, doc_title="Acme Handbook", tenant_id="acme")
    await ingest_text(GLOBEX, doc_title="Globex Secrets", tenant_id="globex")
    docs = await KnowledgeOSRetriever(tenant_id="acme").ainvoke("contractor JWT tokens expire")
    assert docs
    assert all(d.metadata["doc_title"] == "Acme Handbook" for d in docs)
    assert not any("Globex" in d.page_content for d in docs)


def test_sync_invoke_outside_loop():
    asyncio.run(_seed())
    docs = KnowledgeOSRetriever().invoke("JWT expiry for contractor accounts")
    assert docs and "4-hour" in docs[0].page_content


async def test_sync_invoke_inside_loop_raises():
    with pytest.raises(RuntimeError, match="ainvoke"):
        KnowledgeOSRetriever().invoke("anything")

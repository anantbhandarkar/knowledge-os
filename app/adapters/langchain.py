"""LangChain retriever over the knowledge-os retrieval stages.

Use this class when a LangChain app needs the same search that the LangGraph
pipeline runs: hybrid retrieval (vector plus BM25), rank fusion and reranking.
It does not search by itself. It builds a PipelineState and calls the existing
`retrieval.retrieve` and `rerank.fuse_and_rerank` stages, which read the active
store in `runtime.STORE` (pgvector in production, in-memory in tests).

The tenant and ACL filter stays inside the store. This adapter only passes
`tenant_id` and `acl_tags` down, so a caller can never skip the filter here.

Call `ainvoke` from async code. The sync `invoke` works only when no event loop
is running in the current thread.
"""

from __future__ import annotations

import asyncio

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app import rerank, retrieval
from app.models import PipelineState


class KnowledgeOSRetriever(BaseRetriever):
    """Return up to `k` ACL-filtered, reranked chunks as LangChain Documents."""

    tenant_id: str = "default"
    acl_tags: list[str] = Field(default_factory=list)
    k: int = 8

    async def _search(self, query: str) -> list[Document]:
        state = PipelineState(
            query=query, tenant_id=self.tenant_id, acl_tags=list(self.acl_tags)
        )
        state = await retrieval.retrieve(state)
        state = await rerank.fuse_and_rerank(state)
        return [
            Document(
                page_content=ev.text,
                metadata={
                    "chunk_id": ev.chunk_id,
                    "doc_title": ev.doc_title,
                    "section_path": ev.section_path,
                    "page_numbers": ev.page_numbers,
                    "rerank_score": ev.rerank_score,
                },
            )
            for ev in state.evidence[: self.k]
        ]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return await self._search(query)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "KnowledgeOSRetriever.invoke cannot run inside a running event "
                "loop. Use `await retriever.ainvoke(query)` instead."
            )
        return asyncio.run(self._search(query))

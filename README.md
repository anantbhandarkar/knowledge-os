<div align="center">

<img src="./assets/logo.png" alt="Knowledge OS" width="160" />

# Knowledge OS

### A retrieval-first knowledge engine that cites its sources and abstains when evidence is thin.

**Verify → then generate.** Every answer is grounded in your documents, cited to the exact span, and abstained on when the evidence isn't there. Designed for enterprise corpora, with multi-tenant access control, and provider-agnostic across Anthropic, OpenAI, Gemini, and local models.

<p>
<a href="#-quickstart"><img src="https://img.shields.io/badge/quickstart-5%20min-22c55e?style=for-the-badge" alt="Quickstart" /></a>
<a href="./docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/architecture-diagrams-6366f1?style=for-the-badge" alt="Architecture" /></a>
</p>

<p>
<a href="https://github.com/anantbhandarkar/knowledge-os/actions/workflows/ci.yml"><img src="https://github.com/anantbhandarkar/knowledge-os/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
<img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0" />
<img src="https://img.shields.io/badge/python-3.12+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.12+" />
<img src="https://img.shields.io/badge/FastAPI-async-009688.svg?logo=fastapi&logoColor=white" alt="FastAPI" />
<img src="https://img.shields.io/badge/orchestration-LangGraph-1c3c3c.svg" alt="LangGraph" />
<img src="https://img.shields.io/badge/store-PostgreSQL%20%2B%20pgvector-336791.svg?logo=postgresql&logoColor=white" alt="pgvector" />
<img src="https://img.shields.io/badge/PRs-welcome-ff69b4.svg" alt="PRs welcome" />
<img src="https://img.shields.io/badge/status-paused%20after%20Phase%201-f59e0b.svg" alt="Status: paused after Phase 1" />
</p>

> **Status: paused after Phase 1.** The offline Express Lane works end to end and is covered by tests. The Deep Lane, knowledge graph, visual retrieval and UI are not built. The performance figures below are design targets, not measurements. See [Project Status](#-project-status).

[**Quickstart**](#-quickstart) · [**Features**](#-key-features) · [**Architecture**](#-architecture) · [**Enterprise Guide**](./docs/ENTERPRISE_GUIDE.md) · [**Roadmap**](#-roadmap) · [**Contributing**](#-contributing) · [**License**](#-license)

</div>

---

## 📚 Table of Contents

- [Why Knowledge OS?](#-why-knowledge-os)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [The Pipeline](#-the-pipeline)
- [Quickstart](#-quickstart)
- [Configuration](#-configuration)
- [API](#-api)
- [Performance](#-performance)
- [Project Status](#-project-status)
- [Roadmap](#-roadmap)
- [How It Compares](#-how-it-compares)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🧭 Why Knowledge OS?

Most "enterprise RAG" is a vector-search chatbot: embed chunks, run `top_k`, stuff the prompt, and hope the LLM doesn't make things up. It does. In regulated, high-stakes settings — legal, finance, security, healthcare — *plausible-but-wrong* is worse than *no answer*.

**Knowledge OS inverts the contract.** Truth lives in your documents, databases, and graphs — never in the model's weights. The LLM is a *processing engine over retrieved evidence*, not a source of facts. Concretely:

| Principle | What it means for you |
|---|---|
| 🔒 **Verify → then generate** | No token is produced until retrieved evidence passes a grounding gate. Fail → repair loop, then abstain. |
| 📌 **Cite every claim** | Each sentence maps to a `doc_id`, page, section, and **character span** — render clickable highlights like NotebookLM. |
| 🙅 **Abstain when unsure** | "I don't have sufficient evidence" is a correct, first-class answer. |
| 🧬 **Multi-representation** | One corpus → canonical chunks + hierarchical summaries + synthetic Q&A + retrieval anchors + entity index + knowledge graph. |
| 🔀 **Hybrid retrieval** | Vector + BM25 + graph + SQL + summary + Q&A, fused (RRF/DBSF) and **always reranked** with a cross-encoder. |
| ⚡ **Two-lane orchestration** | An **Express Lane** answers 60–70% of queries deterministically in <1s; a constrained-agentic **Deep Lane** handles multi-hop work. |
| 🏢 **Multi-tenant by design** | ACL filtering happens *before* retrieval, at the database, in the `WHERE` clause. No cross-tenant leakage. |

> **Knowledge OS is NOT** a `top_k` chatbot, a prompt-engineering wrapper, or a system that trusts the LLM to "know" your enterprise.

---

## ✨ Key Features

- **🚦 Express / Deep lane routing** — intent classification routes simple lookups to a fast deterministic path and complex queries to a LangGraph state machine with repair loops. No query pays for orchestration it doesn't need.
- **🛡️ Closed-book verification gate** — structured `{claim, evidence_span, confidence}` outputs checked by a cheap model; unsupported claims are stripped before they reach the user.
- **🔁 Bounded repair loop** — on weak evidence the Deep Lane reformulates, expands modes, escalates tools, and retries (max 3) — then abstains gracefully.
- **🧩 Pluggable everything** — `Embedder`, `Reranker`, `Generator`, and `VectorStore` are `Protocol`s. Swap Gemini ↔ OpenAI ↔ local with a config line.
- **🗄️ Swappable vector store** — `PgVectorStore` (default, one SQL query for vector + BM25 + ACL) scales to ~2M chunks; `TurboVecStore` (quantized, 8× less RAM) flips on via `VECTOR_STORE=turbovec` for 5M+ chunks — **zero pipeline changes**.
- **🧠 Contextual embeddings** — every chunk is prefixed with document/section context before embedding (Anthropic's technique), cutting retrieval-failure rates dramatically.
- **📄 Full-document stuffing** — when retrieval concentrates on ≤5 docs that fit the window, stuff whole parsed docs instead of fragments (the NotebookLM pattern).
- **📊 Eval-gated** — RAGAS faithfulness/relevancy/precision + a golden dataset + regression CI. Faithfulness is meant to be measured with the golden set, not asserted.
- **🔭 Observable** — OpenTelemetry traces per stage, Langfuse/Phoenix integration, and an explicit failure taxonomy (ACL contamination, citation drift, repair exhaustion…).
- **🔌 Headless + embeddable** — SSE/WebSocket streaming backend and a framework-agnostic `<rag-chat>` Web Component that drops into any host app.

---

## 🏛️ Architecture

Four layers: **offline corpus engineering** builds the stores; the **online query pipeline** forks into Express/Deep lanes; the **VectorStore abstraction** hides the storage engine; **cross-cutting** concerns (security, memory, observability, eval) wrap both.

```mermaid
flowchart TB
    UI["React UI / &lt;rag-chat&gt;"] --> EP["FastAPI · SSE/WebSocket"]
    EP -. "ingest" .-> OFFLINE
    EP --> CLASS

    subgraph OFFLINE["Stage 0-1 · Corpus Engineering (build-time)"]
        PARSE["Parse · Docling/OCR/python-docx"] --> CANON["Canonicalize + Dedup + Lineage"]
        CANON --> CHUNK["Structure-aware Chunking + Context prefix"]
        CHUNK --> REP["Representations · summaries/Q&amp;A/anchors/entities/graph"]
        REP --> EMB["Embed"]
    end

    subgraph ONLINE["Stage 2-7 · Query Pipeline · LangGraph"]
        CLASS["Classify + Route"] -->|"Express 60-70%"| EXP["Hybrid retrieve → rerank → light verify"]
        CLASS -->|"Deep"| DEEP["Plan → multi-mode retrieve → tools → fuse → rerank"]
        EXP --> ASM["Context Assembly · chunks vs full-doc"]
        DEEP --> ASM
        ASM --> VER{"Verify · grounding/contradiction/confidence"}
        VER -->|"pass"| GEN["Generate + Cite · span coordinates"]
        VER -->|"weak · Deep · max 3"| DEEP
        VER -->|"insufficient"| ABS["Abstain"]
    end

    subgraph STORE["VectorStore abstraction"]
        VS{{"VectorStore · add/search/delete"}}
        VS --> PG[("PgVectorStore — default")]
        VS --> TV[("TurboVecStore — 5M+ chunks")]
    end

    EMB --> VS
    EXP --> VS
    DEEP --> VS
    GEN --> UI
```

📐 **Full diagrams** (system, query lifecycle, VectorStore two-step retrieval, latency budget) live in **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**.

---

## 🔬 The Pipeline

```
0. Corpus Engineering   → parse · normalize · dedup · chunk · enrich
1. Representations       → summaries · Q&A · anchors · entities · graph
2. Understand + Classify → intent → Express Lane | Deep Lane
3. Retrieve              → hybrid (vector + BM25 + graph + SQL + Q&A + summary)
4. Fuse + Rerank         → RRF/DBSF fusion → cross-encoder rerank (mandatory)
5. Context Assembly      → chunk assembly OR full-document stuffing
6. Verify                → grounding · contradiction · confidence (gate)
7. Repair (Deep only)    → reformulate · expand · retry (max 3)
8. Generate + Cite       → evidence-only · span-level citations
9. Evaluate + Observe    → RAGAS · traces · failure taxonomy · regression
```

Each stage is an independent, testable module under [`app/`](./app). The online pipeline is a compiled **LangGraph** state machine ([`app/graph.py`](./app/graph.py)) — auditable, with explicit state transitions, exactly what regulated deployments require.

---

## 🚀 Quickstart

> **Runs offline out of the box.** The default mode uses deterministic embeddings and an *extractive* generator (it only returns text taken from retrieved passages), so the Express Lane works with **no API keys and no Postgres**. Set `KOS_MODE=api` for real LLMs and `VECTOR_STORE=pgvector` for production storage.

### Option A — Docker Compose

```bash
git clone https://github.com/anantbhandarkar/knowledge-os.git
cd knowledge-os
docker compose up -d --build     # offline mode, zero config
# API live at http://localhost:8000  (Swagger at /docs)
# The bundled demo corpus auto-ingests on startup.
```

### Option B — Local (Python 3.12+)

```bash
git clone https://github.com/anantbhandarkar/knowledge-os.git
cd knowledge-os
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.api:app --reload     # demo corpus auto-ingests on startup
```

### Ask a question

```bash
curl -s http://localhost:8000/health
# {"status":"ok","mode":"offline","chunks":15}

curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the JWT expiry for contractor accounts?"}'
```

Real, verified output from the bundled demo corpus:

```jsonc
{
  "answer": "Contractor accounts are issued JWT tokens with a 4-hour TTL, reflecting their reduced trust level. [platform-security-policy]",
  "lane": "express",
  "verification_result": "pass",
  "citations": [{ "source_doc_title": "platform-security-policy", "section_path": ["Authentication", "Token Management"], "...": "..." }]
}
```

Ask something the corpus doesn't cover and it **abstains instead of guessing**:

```jsonc
// "What is the password policy on the Moon?"
{ "answer": "I don't have sufficient evidence to answer this confidently...", "verification_result": "abstain" }
```

### Ingest your own documents

Raw text:
```bash
curl -s -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "# My Policy\n\nTokens expire after 1 hour.", "doc_title": "My Policy"}'
```

A real file (PDF / DOCX / PPTX / HTML / MD) — parsed into **canonical JSON** first, never consumed raw:
```bash
curl -s -X POST http://localhost:8000/ingest/file \
  -F "file=@./security-policy.pdf" \
  -F "tenant_id=acme" -F "acl_tags=security-team"
# The structure-preserving canonical JSON is written to data/canonical/<doc>.json
```

```jsonc
// /chat returns the answer plus citation coordinates for clickable highlights
{
  "answer": "Contractor JWT tokens expire after 4 hours.",
  "citations": [{
    "claim_text": "Contractor JWT tokens expire after 4 hours",
    "source_doc_title": "Platform Security Policy v3.2",
    "page": 12, "section_path": ["Authentication", "Token Management"],
    "evidence_span": "Contractor accounts are issued JWT tokens with a 4-hour TTL...",
    "span_start_char": 1247, "span_end_char": 1312, "confidence": 0.94
  }],
  "verification_result": "pass",
  "retrieval_confidence": 0.91
}
```

### Run it in code

```python
from app.graph import COMPILED_GRAPH
from app.models import PipelineState

state = await COMPILED_GRAPH.ainvoke(
    PipelineState(query="Who owns the auth-service?", tenant_id="acme")
)
print(state["answer"], state["citations"])
```

---

## ⚙️ Configuration

Providers and stores are wired via config, never code. Swapping is one line:

```yaml
# config/providers.yaml
embeddings:
  default: gemini-embed          # or: openai-3-large | local-bge
rerank:
  default: cohere-rerank-4        # or: qwen3-reranker-4b | minilm (CPU)
generation:
  default: claude                 # or: gemini | openrouter | local
store:
  vector: pgvector                # or: turbovec  (set VECTOR_STORE=turbovec)
  lexical: postgres_fts
```

Secrets come from environment variables (`ANTHROPIC_API_KEY`, `COHERE_API_KEY`, …) — never hardcoded.

---

## 🔌 API

| Endpoint | Method | Purpose |
|---|---|---|
| `/ingest` | POST | Upload and process documents |
| `/chat` | POST | Conversational RAG query (streaming, with citations) |
| `/search` | POST | Direct retrieval, no generation |
| `/reindex` | POST | Trigger reindexing (full or partial) |
| `/feedback` | POST | Submit user feedback on an answer |
| `/health` | GET | Health & readiness |
| `/metrics` | GET | Pipeline metrics & per-stage latency |

---

## ⚡ Performance

Design targets. These have not been measured on a production-scale corpus:

| Target | Express Lane | Deep Lane |
|---|---|---|
| End-to-end P95 | **< 2s** | < 5s |
| First token | **< 1s** | < 3s |
| Retrieval P95 | < 500ms | < 1.5s |
| Reranking P95 | < 300ms | < 500ms |
| Intent classification | < 100ms | < 100ms |

Express Lane carries 60–70% of traffic → blended P95 stays under 3s. Optimization levers: async parallel retrieval, reranker batching, semantic caching, adaptive retrieval depth, and complexity-based model selection.

---

## 📍 Project Status

Knowledge OS is **paused after Phase 1**. Current state of the scaffold:

**✅ Express Lane runs end-to-end offline today** — ingest → hybrid retrieve → rerank → verify → cited answer (or abstention). Verified by `tests/test_smoke.py`.

| Module | Status |
|---|---|
| `app/graph.py` — LangGraph spine + lane fork + repair loop | ✅ complete |
| `app/models.py` — typed domain contracts | ✅ complete |
| `app/vectorstore/` — `VectorStore` + `InMemoryVectorStore` | ✅ complete (offline) |
| `app/ingest.py` — heading-aware chunking + contextual prefix | ✅ complete |
| `app/retrieval.py` — ACL-filtered hybrid (vector + BM25) | ✅ complete |
| `app/rerank.py` — RRF fusion + reranker | ✅ complete |
| `app/verify.py` / `app/routing.py` — gate + lane decisions | ✅ starter defaults (tunable) |
| `app/generation.py` — extractive default + grounding judge | ✅ complete (offline) |
| `app/api.py` — FastAPI `/chat` `/ingest` `/ingest/file` `/search` `/health` | ✅ complete |
| Real LLM providers — DeepSeek, OpenRouter, OpenAI-compatible (`KOS_MODE=api`) | ✅ complete (live-tested) |
| `PgVectorStore` + `TurboVecStore` (two-step) | ✅ complete (live-tested) |
| `app/parsing/` — PDF/DOCX/PPTX/HTML/MD → **canonical JSON** (+ pandoc, opt-in Docling, LLM refine) | ✅ complete |
| `app/representations.py` — summaries, synthetic Q&A, anchors, entity index | ✅ complete |
| `app/security/guardrails.py` — PII redaction, prompt-injection, RBAC→ACL | ✅ complete |
| `app/cache.py` — semantic answer cache · `app/evals/` — faithfulness + golden set | ✅ complete |
| Deep Lane LLM planner, knowledge graph, ColPali, React UI, K8s | ⏳ remaining |

### What this proves

Each row links to the code and to a test or a committed eval output. All tests run offline in CI (no model download, no API key). Numbers come from a local run on the 3-document demo corpus and the 6-item golden set; they are small-sample results, not benchmarks.

| Capability | Code | Evidence | Measured result |
|---|---|---|---|
| Cross-encoder reranking (Hugging Face, PyTorch) | [`app/providers/cross_encoder.py`](app/providers/cross_encoder.py) | [`evals/results/rerank_compare.json`](evals/results/rerank_compare.json), [`tests/test_cross_encoder.py`](tests/test_cross_encoder.py) | Grounded-answer rate 3/6 (lexical) → 4/6 (`ms-marco-MiniLM-L-6-v2`) |
| Model fallback + timeout | [`app/providers/gateway.py`](app/providers/gateway.py), [`app/runtime.py`](app/runtime.py) `build_gateway` | [`tests/test_gateway.py`](tests/test_gateway.py), [`tests/test_runtime_gateway.py`](tests/test_runtime_gateway.py) | Error and timeout fall through to the next model; a down LLM ends at the extractive floor |
| Response cache (prompt hash) | [`app/providers/gateway.py`](app/providers/gateway.py) `PromptCache` | [`tests/test_gateway.py`](tests/test_gateway.py) | Same prompt → 1 model call; TTL expiry, LRU eviction, failures not cached |
| LangChain retriever adapter | [`app/adapters/langchain.py`](app/adapters/langchain.py) | [`tests/test_langchain_adapter.py`](tests/test_langchain_adapter.py) | Same ACL-filtered hybrid retrieval + rerank; tenant isolation tested |
| Model registry, golden-gated promotion | [`app/evals/registry.py`](app/evals/registry.py) | [`registry/runs.jsonl`](registry/runs.jsonl), [`registry/champion.json`](registry/champion.json), [`tests/test_registry.py`](tests/test_registry.py) | 3 runs recorded; cross-encoder run promoted; a later 3/6 run refused as a regression |
| Incident runbook | [`docs/runbook.md`](docs/runbook.md) | Steps link to `verify.py`, `gateway.py`, `pgvector.py` | Bad answers, model down, slow database |
| Responsible AI | [`docs/responsible-ai.md`](docs/responsible-ai.md) | Abstain item is a hard veto in `golden_gate` | Data flows, abstain policy, human review, and listed gaps |

Reproduce: `pip install -e ".[dev,rerank,langchain]"`, then `python -m app.evals.compare_rerank` and `python -m app.evals.registry record --reranker cross-encoder --promote`.

---

## 🗺️ Roadmap

- [x] **Phase 1 — Foundation** *(Weeks 1–4)* · PDF/Markdown parsing, structure-aware chunking, contextual embeddings, `PgVectorStore`, hybrid retrieval (Express Lane), cross-encoder reranking, lightweight verification, citation-grounded streaming generation, FastAPI, Docker, 50-question golden set.
- [x] **Phase 2 — Intelligence** *(partial)* · ✅ document & section summaries, synthetic Q&A + anchors, entity index (`app/representations.py`); ✅ **canonical-JSON ingestion** for PDF/DOCX/PPTX/HTML (`app/parsing/`). ⏳ Deep Lane LLM planner, knowledge graph, memory layer.
- [x] **Phase 3 — Enterprise** *(partial)* · ✅ multi-tenant ACL (pre-retrieval, in SQL), `TurboVecStore`, guardrails (PII/redaction + prompt-injection + RBAC→ACL). ⏳ ColQwen2.5 visual retrieval, SQL/API tools, React UI, distributed tracing.
- [x] **Phase 4 — Scale + Optimize** *(partial)* · ✅ semantic cache (`app/cache.py`), cost-aware provider routing, faithfulness eval + golden set (`app/evals/`). ⏳ Kubernetes, GraphRAG communities, DSPy, drift detection.

> 📖 **New here?** Read the **[Enterprise Adoption Guide](./docs/ENTERPRISE_GUIDE.md)** — how to take this from `docker compose up` to a production RAG for your org, including the canonical-JSON ingestion philosophy and the parsing quality ladder.

---

## 🆚 How It Compares

| | Knowledge OS | `top_k` RAG bot | Generic agent framework |
|---|---|---|---|
| Verify-before-generate gate | ✅ hard gate | ❌ | ⚠️ optional |
| Span-level citations | ✅ char offsets | ⚠️ doc-level | ⚠️ varies |
| Abstains on weak evidence | ✅ first-class | ❌ guesses | ⚠️ varies |
| Deterministic fast path | ✅ Express Lane | ✅ (only path) | ❌ always agentic |
| Multi-tenant ACL pre-filter | ✅ in DB | ❌ filter-after | ❌ |
| Pluggable vector store at scale | ✅ pg ↔ TurboVec | ❌ | ⚠️ |

> Knowledge OS composes proven building blocks (**LlamaIndex** for retrieval, **LangGraph** for orchestration, **RAGAS** for eval) rather than reinventing them — and adds the verify-gate and lane routing on top.

---

## 🤝 Contributing

Contributions are welcome and appreciated! Knowledge OS is intentionally modular so each pipeline stage can be improved independently.

1. **Fork** and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep changes **typed** (strict mypy) and **async-first**; add unit tests for new modules.
3. Run the suite: `pytest && ruff check . && mypy app`.
4. Open a PR describing **what** changed and **which pipeline stage** it touches.

Good first issues: implement `classify_lane` routing heuristics, add a parser for a new format, wire an additional reranker backend, or expand the golden dataset. See [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) to orient yourself before diving in.


---

## 📄 License

Knowledge OS is licensed under the **[Apache License 2.0](./LICENSE)**.

You are free to use, modify, and distribute it — including commercially — provided you preserve the license and notices. The Apache 2.0 license also includes an **express grant of patent rights** from contributors to users, which makes it a safe choice for enterprise adoption.

```
Copyright 2026 The Knowledge OS Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

## 🙏 Acknowledgements

Knowledge OS stands on the shoulders of the open-source RAG ecosystem — **LlamaIndex**, **LangGraph/LangChain**, **RAGAS**, **pgvector**, **Docling**, and the contextual-retrieval and RAPTOR research lines. Inspired by the production patterns of **RAGFlow**, **Haystack**, and **NotebookLM**.

<div align="center">

**Answers with sources, or an abstention.**

🐛 [Report a bug](https://github.com/anantbhandarkar/knowledge-os/issues) · 💡 [Request a feature](https://github.com/anantbhandarkar/knowledge-os/issues) · 📖 [Architecture](./docs/ARCHITECTURE.md)

</div>

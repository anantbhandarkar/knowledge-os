# Responsible AI: data handling, abstain policy, human review

This document states what the code does today. Each claim links to the code path
or the test that proves it. A section titled "Not yet" lists the gaps. Knowledge OS
is pre-release software and has no production users.

## 1. Data handling

| Data | Where it goes | Code path |
|---|---|---|
| Uploaded documents | Parsed to canonical JSON and written to `data/canonical/` on local disk | [`app/ingest.py`](../app/ingest.py) `persist_canonical` |
| Chunks and vectors | The active store: in memory (default) or PostgreSQL + pgvector | [`app/runtime.py`](../app/runtime.py), [`app/vectorstore/`](../app/vectorstore/) |
| Query and retrieved evidence, offline mode | Never leave the process. No network calls. | [`app/providers/offline.py`](../app/providers/offline.py) |
| Query and retrieved evidence, `KOS_MODE=api` | Sent to the configured LLM provider (OpenRouter or DeepSeek) | [`app/providers/openai_compat.py`](../app/providers/openai_compat.py) |
| Cross-encoder reranking | Runs locally on PyTorch. The query never leaves the machine. Only the model weights are downloaded, once. | [`app/providers/cross_encoder.py`](../app/providers/cross_encoder.py) |
| Generated answers | Prompt cache in process memory, one-hour TTL, cleared on restart | [`app/providers/gateway.py`](../app/providers/gateway.py) `PromptCache` |

Tenant isolation: every search takes `tenant_id` and `acl_tags`, and the store
applies them inside the query (a SQL `WHERE` clause for pgvector), not after it
([`app/vectorstore/base.py`](../app/vectorstore/base.py)). The LangChain adapter
passes the same values down and cannot skip the filter
([`app/adapters/langchain.py`](../app/adapters/langchain.py)). Proof:
`test_acl_isolation_between_tenants` in
[`tests/test_langchain_adapter.py`](../tests/test_langchain_adapter.py).

The prompt cache key is a hash of the query and the exact evidence (chunk ids and
text). Two tenants get the same cached answer only if their searches returned the
same chunks, which the ACL filter already allowed both of them to read.

## 2. Abstain policy

The engine must not answer when the evidence is weak. The gate in
[`app/verify.py`](../app/verify.py) `decide_gate` turns three scores into one
decision:

- **PASS** when the blend of grounding and retrieval confidence is at least
  `PASS_THRESHOLD` (0.70) and at least half the evidence has a citable source span.
- **REPAIR** (Deep lane only) when the scores are in the middle, or when sources
  contradict each other. The Express lane never repairs. It abstains instead.
- **ABSTAIN** when the blend is under `REPAIR_FLOOR` (0.35), or when the repair
  budget is spent.

An abstain answer says that the evidence is not sufficient and names the documents
that were found, so that a person can check them
([`app/generation.py`](../app/generation.py) `abstain`).

The default offline generator is extractive. It only quotes sentences from the
evidence, so it cannot invent a fact. The model gateway puts it last in the
fallback chain, so an LLM outage degrades to quoted answers, not to invented ones
([`app/runtime.py`](../app/runtime.py) `build_gateway`).

Proof: the golden set has an unanswerable question that must abstain
([`app/evals/golden.py`](../app/evals/golden.py)). Every recorded eval run counts
it, and the registry refuses to promote any run that answers it
([`app/evals/registry.py`](../app/evals/registry.py) `golden_gate`,
[`tests/test_registry.py`](../tests/test_registry.py)
`test_refuses_unsafe_run_even_with_high_rate`).

The abstain policy has a cost. On the current golden set, the engine also abstains
on some questions that it can answer. See the measured rates in
[`evals/results/rerank_compare.json`](../evals/results/rerank_compare.json).

## 3. Human review

- **Model and prompt changes.** A change to the generator, the system prompt or
  the reranker is a new eval run. The prompt version is a hash of the system
  prompt, so any prompt edit gets a new version
  ([`app/providers/openai_compat.py`](../app/providers/openai_compat.py)
  `PROMPT_VERSION`). The registry is plain files (`registry/runs.jsonl`,
  `registry/champion.json`), so a promotion is a diff that a person reviews in a
  pull request before it merges.
- **Gate thresholds.** `PASS_THRESHOLD` and `REPAIR_FLOOR` are constants in code.
  A change needs a pull request with golden-set runs before and after.
- **Abstained questions.** Each abstain response lists the documents found. A
  reviewer can use that list to add a missing document or a golden-set item.
- **Golden set.** New failure cases go into
  [`app/evals/golden.py`](../app/evals/golden.py) with the expected fact and
  decision, by pull request.

## 4. Not yet

These gaps are real. Do not describe them as done.

- The PII redaction and prompt-injection checks in
  [`app/security/guardrails.py`](../app/security/guardrails.py) are tested
  functions, but the `/chat` and `/ingest` endpoints do not call them yet.
- The demo API reads `tenant_id` and `acl_tags` from the request body. A real
  deployment must take them from an authenticated identity, never from the body.
- There is no audit log of questions, answers and gate decisions yet.
- There is no review queue for abstained questions. Review today means reading
  logs and API responses.
- The golden set has 6 items. It is a smoke test for regressions, not a measure of
  quality on real documents.

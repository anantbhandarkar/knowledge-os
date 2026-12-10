# Incident runbook

This runbook covers three incidents: bad answers, a model that is down, and a slow
database. Each step names the code path that it depends on. Knowledge OS is
pre-release software. No production deployment uses this runbook yet. The steps
are written so that they work against the code in this repository today.

## 0. First five minutes (all incidents)

1. Call `GET /health`. It returns the mode (`offline` or `api`) and the chunk count
   from the active store ([`app/api.py`](../app/api.py) `health`).
2. Send one known-good question to `POST /chat`. Use a golden question from
   [`app/evals/golden.py`](../app/evals/golden.py), for example
   "How long are audit logs retained?".
3. Read `verification_result` and `retrieval_confidence` in the response.
4. Match the symptom to a section below.

| Symptom | Section |
|---|---|
| Wrong, uncited or too many "insufficient evidence" answers | 1. Bad answers |
| `/chat` returns 500, or logs show `model ... failed` | 2. Model down |
| `/chat` and `/search` are slow, `/health` is slow | 3. Slow database |

## 1. Bad answers

The verification gate decides PASS, REPAIR or ABSTAIN
([`app/verify.py`](../app/verify.py) `decide_gate`). A bad answer means one of
three things: retrieval found the wrong evidence, the gate passed weak evidence,
or the gate abstained on good evidence.

1. Call `POST /search` with the failing query. It runs retrieval and reranking
   only, with no generation ([`app/api.py`](../app/api.py) `search`).
2. If the right chunk is missing from the evidence, the problem is retrieval or
   ingestion. Check that the document was ingested for the same `tenant_id` and
   `acl_tags`. The store filters by tenant and ACL during the search
   ([`app/vectorstore/base.py`](../app/vectorstore/base.py)).
3. If the right chunk is present but ranked low, the problem is reranking. Compare
   the lexical and cross-encoder rerankers on the golden set:

   ```bash
   python -m app.evals.compare_rerank --out evals/results/rerank_compare.json
   ```

4. If the evidence is right but the gate decision is wrong, read
   `PASS_THRESHOLD` and `REPAIR_FLOOR` in [`app/verify.py`](../app/verify.py).
   Do not change a threshold without a golden-set run before and after.
5. Record a run and compare it with the promoted champion:

   ```bash
   python -m app.evals.registry record --reranker cross-encoder
   python -m app.evals.registry show
   ```

6. To roll back, deploy the configuration in `registry/champion.json`
   (generator, prompt version, reranker). The registry refuses to promote a run
   that answers an unanswerable question or scores below the champion
   ([`app/evals/registry.py`](../app/evals/registry.py) `golden_gate`).
7. Add the failing query to the golden set in a pull request, with the expected
   fact and the expected decision. The next eval run then guards against it.

## 2. Model down or slow

In `KOS_MODE=api` the runtime wraps the LLM in a model gateway
([`app/runtime.py`](../app/runtime.py) `build_gateway`,
[`app/providers/gateway.py`](../app/providers/gateway.py) `ModelGateway`).
The chain is: primary LLM, then an optional second LLM, then the extractive
generator. Each model call has a timeout (`KOS_MODEL_TIMEOUT_S`, default 30 s).

1. Search the logs for `model <name> failed (...); trying next`. The logger name is
   `app.providers.gateway`. One line per failed attempt.
2. If the logs show fallbacks but `/chat` still answers, users get answers from the
   next model in the chain. If the extractive floor answered, the answer is a
   verbatim quote from the evidence with a `[doc_title]` citation. It is grounded,
   but less fluent.
3. If `/chat` returns 500 with `GatewayError: all models failed`, every model in the
   chain failed. This happens only when `KOS_EXTRACTIVE_FLOOR=0`. Set it back to `1`
   (the default) unless a policy forbids extractive answers.
4. To add a second LLM, set `KOS_FALLBACK_PROVIDER` (`openrouter` or `deepseek`)
   and, if needed, `KOS_FALLBACK_MODEL`. Restart the API.
5. If the provider is slow but not down, lower `KOS_MODEL_TIMEOUT_S`. The gateway
   then moves to the next model sooner.
6. Repeated identical questions with identical evidence come from the prompt cache
   (TTL one hour, in process memory). A provider outage does not affect a cached
   answer. A restart clears the cache.

Proof: [`tests/test_gateway.py`](../tests/test_gateway.py) (error, timeout, cache
hit, all-fail) and [`tests/test_runtime_gateway.py`](../tests/test_runtime_gateway.py)
(a down LLM falls back to the extractive floor).

Known gap: the gateway counters (`stats`, `last_served_by`) are not exposed on an
HTTP endpoint yet. Read them from the logs.

## 3. Slow database (pgvector)

With `VECTOR_STORE=pgvector`, every `/chat` and `/search` call runs one vector
query and one full-text query against PostgreSQL
([`app/vectorstore/pgvector.py`](../app/vectorstore/pgvector.py)).

1. Call `GET /health`. It runs a `count(*)` through the same connection pool. If it
   is slow, the database or the pool is the bottleneck, not the model.
2. The pool size is fixed in code: `min_size=1, max_size=4`
   (`PgVectorStore.setup`). Under load, requests wait for a free connection. Check
   `pg_stat_activity` for active and idle sessions from the API.
3. Confirm that the indexes exist: `chunks_vec_idx` (HNSW, cosine) and
   `chunks_tsv_idx` (GIN). The `setup` method creates both with
   `CREATE INDEX IF NOT EXISTS`. A missing index turns each query into a full scan.
4. Look for a long-running query or a migration that holds locks
   (`pg_stat_activity`, `pg_locks`). Cancel it only after you know what it is.
5. If the database stays slow, switch to `VECTOR_STORE=memory` for a demo only.
   Do not do this for real tenants. The in-memory store loses all data on restart.

Known gaps: there is no statement timeout and no pool metric yet. Both are
follow-ups.

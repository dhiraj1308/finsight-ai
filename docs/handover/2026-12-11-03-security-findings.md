# Handover 3/6 — Security Review Findings

Date: 2026-12-11 · Scope: CORS, auth, upload validation, PDF parsing, SQL, secrets, logs, error responses, dependencies

## Fixed (high-confidence, no behavior break for local use)

1. **CORS wildcard `allow_origins=["*"]`** (`src/api/app.py`) — the Streamlit frontend calls the API from Python (`requests`), not the browser, so restriction cannot break the app. Now loopback-only defaults (`localhost:8501`, `127.0.0.1:8501`, `localhost:3000`) with a comma-separated `CORS_ALLOW_ORIGINS` env override; the helper strips empty entries and cannot produce a wildcard. (`d5b4bc2`)
2. **Unbounded upload buffering before the 10 MB cap** (`src/api/routers/ingest.py`) — see defect #1 in Handover 2; peak memory now ~10 MB + 1 MB. (`d5b4bc2` introduced the router cap, `a202b57` moved the check ahead of body buffering.)
3. **`/chat` 500 leaked raw exception text to clients** — now a fixed generic detail, full traceback retained server-side. (`d5b4bc2`)
4. **Sensitive transaction/LLM content at INFO log level** — question, answer, tool args/results, raw LLM reply demoted to DEBUG. (`d5b4bc2`)

## Accepted-as-design (documented, not fixed)

5. **No API authentication** — intentional for a local single-user app; introducing auth would break the local workflow. Documented in the README security note. Permissive `allow_methods`/`allow_headers` retained for the same reason.
6. **Unauthenticated local API on loopback CORS** — safe as deployed locally; if the app is ever exposed to a network, authentication and TLS must be added first.
7. **Categorizer model persistence** — the vector store resets to empty on corrupt load (now loudly logged, by design); retrain/re-ingest is the recovery path.

## Verified clean

- **Path traversal**: CSV/PDF filenames sanitized via `Path(filename).name`.
- **SQL injection**: all queries parameterized, including the new dynamic date-range WHERE clause.
- **Secrets**: API key read from env only; `.env` git-ignored; no secrets in code, logs, or commits (diff audited before push).
- **PDF parsing risks**: bounded at 10 MB / 100 pages; `pdfplumber` 0.10.4 pinned.
- **Dependencies**: `pip check` clean; httpx 0.27.2 / sklearn 1.4.0 consistent; no known CVE blockers in the pinned set at review time.

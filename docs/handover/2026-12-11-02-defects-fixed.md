# Handover 2/6 — Defects Found and Fixed (by class)

Date: 2026-12-11 · Audit range: full repository review, fixes on `feature/streamlit-dashboard` (`b9ef141..a202b57`)

Classification at audit: **0 P0, 1 P1, 6 P3**, plus 5 security findings (3 accepted-as-design, 2 to fix). No broken features, no incorrect financial calculations, no SQL injection, no test-order pollution, no dependency incompatibilities. Every defect below was verified by reading the cited code and/or the existing suite before fixing.

## P1 — Resource-exhaustion / unbounded memory

1. **Upload size cap enforced only after full body read** — `src/api/routers/ingest.py` called `await file.read()` before any size check, so an arbitrarily large request was fully buffered in memory before rejection. **Fixed** (`a202b57`): declared `Content-Length` over the 10 MB cap (+64 KB multipart-framing allowance) is rejected without reading the body; requests without `Content-Length` are read in bounded 1 MB chunks and aborted as soon as the cap is exceeded. Peak exposure is now ~10 MB + 1 MB for both CSV and PDF paths.

## P3 — Silent failure / observability

2. **`Categorizer.predict()` bare `except Exception`** — any pipeline error silently degraded every prediction to `Other`/`needs_review` with no log. **Fixed** (`3232c53`): WARNING with merchant and full traceback before the unchanged fallback.
3. **`VectorStore._load()` swallows corruption** — reset to empty store without logging. **Fixed** (`3232c53`): WARNING naming the persist dir. (The reset behavior itself is by design and unchanged.)

## P3 — API contract / correctness

4. **`category` ignored when both dates supplied in `GET /transactions`** — the if/elif chain took the date branch and dropped the category. **Fixed** (`6871c75`): category applied as a case-insensitive post-filter after the date query.
5. **Single date bound silently ignored** — `start_date` alone returned everything. **Fixed** (`6871c75`): `TransactionStore.query_by_date_range` accepts `Optional` bounds with a dynamic parameterized WHERE clause; single-bound queries now filter from/on-or-before that date. Deliberate contract change: a lone invalid ISO date now returns 422 instead of being silently ignored. All existing two-date callers (including the agent's spending-summary tool) unchanged.

## P3 — Privacy / error handling

6. **`/chat` 500 detail leaked exception text** (`detail=f"Agent error: {exc}"`). **Fixed** (`d5b4bc2`): generic `Agent error - please try again.`, full `exc_info` kept server-side.
7. **Transaction content logged at INFO** — question, answer, tool results (merchant+amount) at INFO in `src/agent/agent.py`. **Fixed** (`d5b4bc2`): demoted to DEBUG; a content-free "received question" INFO line remains.

## P3 — Documentation/config accuracy

8. **README Tech Stack listed ChromaDB, LangChain, Prophet** — none in production. **Fixed** (`17aeac3`): actual stack, Running section, local-only security note.
9. **Dead `PROPHET_*` settings** in `src/config.py` / `.env.example`. **Fixed** (`17aeac3`): removed; replaced with documented `CORS_ALLOW_ORIGINS`; forecaster docstrings now list all three eligibility guards. (Docstring-only; the guards and forecasting math were verified correct and untouched.)

## Verified clean (explicitly not defects)

Domain model; CSV/PDF/password-PDF parsing; multi-file upload loop with password isolation; dedup unique index; source-file tracking; anomaly detector; forecaster eligibility (14 distinct expense days, 2 calendar months, 2 source files, income excluded, next-calendar-month dates, same-file re-uploads not double-counted); agent tool registry/dispatch/out-of-scope gate; graceful no-credential degradation; API client retry/typed errors; dashboard KPIs and error display; scripts; `.gitignore`.

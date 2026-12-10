# ARCHITECTURE_AND_CODEBASE_GUIDE.md
# FinSight AI — Architecture and Codebase Guide
Branch: `feature/streamlit-dashboard` · Verified against source at HEAD `42436d7`.

---

## 1. Folder structure (essentials)

```
finsight-ai/
├── README.md, requirements.txt, .env.example, main.py
├── src/
│   ├── config.py                     # Settings singleton (python-dotenv)
│   ├── domain.py                     # Transaction dataclass + VectorStoreIndexError
│   ├── api/
│   │   ├── app.py                    # FastAPI app, CORS, lifespan component loading
│   │   ├── dependencies.py           # AppComponents, create_components(), get_components()
│   │   ├── models.py                 # Pydantic DTOs
│   │   ├── vector_store.py           # NumPy cosine-similarity vector store
│   │   ├── routers/                  # health, transactions, anomalies, forecast, chat, ingest
│   │   └── services/ingest_service.py  # shared post-parse ingestion pipeline
│   ├── ingestion/
│   │   ├── csv_parser.py             # CSV parsing (alias mapping, BOM, row recovery)
│   │   ├── pdf_parser.py            # PDF parsing (tables, password, page/size caps)
│   │   ├── transaction_store.py     # SQLite persistence + dedup
│   │   ├── synthetic_generator.py    # deterministic synthetic statements
│   │   └── pretty_printer.py        # CSV export
│   ├── categorization/categorizer.py # TF-IDF + LogisticRegression
│   ├── anomaly/anomaly_detector.py   # Isolation Forest
│   ├── forecasting/forecaster.py     # EWMA + linear trend, eligibility guards
│   ├── agent/
│   │   ├── agent.py                  # FinancialAgent (direct Groq dispatch)
│   │   └── tools.py                  # 6 plain-Python tool functions
│   └── frontend/
│       ├── app.py                    # Streamlit entry, sidebar navigation
│       ├── services/api.py           # retrying requests APIClient
│       ├── components/               # cards, charts, navbar, uploader
│       └── views/                    # dashboard, upload, transactions, analytics,
│                                     # forecast, anomalies, chat, settings
├── tests/                            # unit + integration (555 tests)
├── scripts/generate_pdf_fixtures.py  # reportlab/pypdf fixture generator
└── data/ (gitignored)                # SQLite DB, vector store, categorizer model
```

`.agents/` exists on disk as untracked prior-agent artifacts and must never be staged.

## 2. Key file responsibilities

| File | Responsibility |
|---|---|
| `src/api/app.py` | FastAPI instance, CORS policy, `lifespan` that builds and caches all components in `app.state.components`, router registration (no prefixes). |
| `src/api/dependencies.py` | `create_components()` (with the Windows torch-before-sklearn import-order workaround), `get_components(request)` (lifespan state with a build-on-demand fallback for tests), `_txn_to_dto`. |
| `src/api/services/ingest_service.py` | Post-parse pipeline: assign `source_file` → categorize → insert (dedup) → incremental vector indexing → anomaly detection (≥10 txns) → `IngestResponse`. Vector/anomaly failures are logged warnings, never fatal. |
| `src/ingestion/transaction_store.py` | SQLite schema, unique dedup index, parameterized queries (`query_by_date_range` with optional open-ended bounds, `query_by_category`, `get_all`). |
| `src/ingestion/csv_parser.py` | Canonicalizes header aliases (debit/withdrawal/charge → `amount`; credit/balance → `_ignore`), parses dates/amounts, per-row warnings, BOM handling. |
| `src/ingestion/pdf_parser.py` | `pdfplumber` table extraction with date/amount regexes; reuses CSVParser's field mapping; 10 MB + 100-page caps; raises `PASSWORD_REQUIRED`/`PASSWORD_INCORRECT`. |
| `src/categorization/categorizer.py` | Train/predict/save/load; confidence threshold 0.60; `Other` + `needs_review` fallback; errors logged as warnings. |
| `src/anomaly/anomaly_detector.py` | IsolationForest (contamination 0.05), `fit_and_score`, `get_anomalies`. |
| `src/forecasting/forecaster.py` | EWMA (α=0.3) + linear trend; per-category, rolling-aggregate and next-calendar-month aggregate forecasts with eligibility guards. |
| `src/api/vector_store.py` | Lazy `SentenceTransformer` embeddings; `.npy` matrix + JSON metadata; index/search/delete with skip-if-unchanged upsert policy; corrupt load resets to empty **with a WARNING log**. |
| `src/agent/agent.py` | Finance-keyword scope gate, JSON tool dispatch, answer synthesis, per-session 3-turn history. |
| `src/agent/tools.py` | `get_spending_summary`, `get_top_merchants`, `get_spending_by_period`, `retrieve_transactions`, `run_forecast`, `get_anomalies`; category synonym resolution; ASCII-safe `Rs.` output. |
| `src/frontend/app.py` | Sidebar radio navigation over the eight views; per-page error display (`st.error` / `st.exception`). |
| `src/frontend/services/api.py` | `requests.Session` with 3-retry/backoff strategy, typed errors including `PasswordRequiredError`/`PasswordIncorrectError`, `FINSIGHT_API_URL` override. |
| `src/config.py` | `Settings` singleton; fails fast (`sys.exit(1)`) on missing `SQLITE_DB_PATH`, `CHROMA_PERSIST_DIR`, `EMBEDDING_MODEL_NAME`, `LLM_API_KEY`; `reset_settings()` for tests. |

## 3. Backend architecture (FastAPI, src/api)

- **Startup:** `lifespan` runs `create_components(settings)` once (the ~10 s
  embedding model load happens here, not per request), builds the
  `FinancialAgent`, and stores everything in `app.state.components`.
- **Per request:** `get_components(request)` returns the shared 5-tuple
  (store, vector_store, categorizer, anomaly_detector, forecaster); if
  `app.state.components` is absent (bare tests/scripts), it builds components
  on the fly.
- **Windows note:** `create_components` eagerly imports torch before sklearn —
  sklearn's BLAS/LAPACK DLLs otherwise block torch's `c10.dll`
  (WinError 1114).
- **CORS:** loopback-only defaults
  (`http://localhost:8501`, `http://127.0.0.1:8501`, `http://localhost:3000`),
  overridable via the comma-separated `CORS_ALLOW_ORIGINS` env var; the
  helper strips empty entries and can never produce a wildcard. Safe because
  the Streamlit frontend calls the API from Python (`requests`), not the
  browser.

### API endpoints

| Method/Path | Behaviour |
|---|---|
| `GET /health` | `{"status": "ok", "service": "FinSight AI"}` — used by the dashboard health indicator. |
| `GET /transactions?start_date&end_date&category` | ISO dates; either bound may be omitted (open-ended range honored); `category` combined with dates as a case-insensitive post-filter; a lone invalid ISO date → **422**. Returns `TransactionDTO[]` (id, date, merchant, amount, category, is_anomaly, anomaly_score, needs_review, source_file), newest first. |
| `GET /anomalies` | `TransactionDTO[]` flagged by the Isolation Forest. |
| `GET /forecast/{category}?days` | Per-category forecast; `days` 1–365 (default 30); 422 on insufficient history (<14 distinct days) or unknown category. |
| `GET /forecast/aggregate?days` | Total-expense forecast (income excluded via merchant-keyword heuristic); same DTO with `category="Total Expenses"`; 422 with a specific message when the eligibility guards fail. |
| `GET /forecast/aggregate/next-month` | One point per day of the **next complete calendar month** after today; same guards. |
| `POST /chat` | Body `{message (≤2000 chars), session_id (≤128 chars)}` → `{answer}`. On internal failure: HTTP 500 with generic detail `"Agent error — please try again."` (full traceback logged server-side, never leaked). |
| `POST /ingest` | Multipart `file` + optional `password` form field. CSV or PDF only (422 otherwise). **10 MB cap enforced before body buffering** (Content-Length pre-check with 64 KB multipart allowance; chunked bodies read in bounded 1 MB chunks). CSV is written to a sanitized basename under `CSV_UPLOAD_DIR`, parsed, then deleted. Password PDFs return 422 `{"error_code": "PASSWORD_REQUIRED"|"PASSWORD_INCORRECT", "detail": ...}`. Success → `IngestResponse{ingested, skipped, warnings (≤10), anomalies_detected, needs_review_count}`. |
| `GET /docs`, `/openapi.json` | FastAPI auto-generated. |

## 4. Frontend architecture (Streamlit, src/frontend)

`app.py` holds a radio navigation over eight view modules; each view's
`render(client)` receives the shared `APIClient` held in `st.session_state`.
`frontend/utils.py` implements programmatic navigation via a
`_pending_page` key + `st.rerun()`. Uploads go through
`components/uploader.py`, which handles multi-file batches and the
password prompt/retry flow driven by the typed password exceptions.
Errors from the API surface as `st.error` (or `st.exception` for unexpected
ones) — the app never hides failures.

## 5. SQLite schema and data flow

```sql
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,            -- ISO yyyy-mm-dd
    merchant TEXT NOT NULL,
    amount REAL NOT NULL,          -- expenses positive; credit columns ignored at parse
    category TEXT NOT NULL DEFAULT '',
    is_anomaly INTEGER NOT NULL DEFAULT 0,
    anomaly_score REAL,
    source_file TEXT NOT NULL DEFAULT '',
    needs_review INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX uq_transaction
    ON transactions(date, merchant, amount, source_file);
```

**Data flow:** upload → parse (CSV/PDF) → `IngestService.process`:
source-file assignment → categorization (if trained) → parameterized INSERT
(`IntegrityError` on the unique index = duplicate → counted in `skipped`) →
incremental vector indexing (only IDs not already indexed) → anomaly refit
(when ≥10 txns) → `IngestResponse`. All queries are parameterized (no SQL
injection surface).

**Amount convention:** expense-positive. Debit/withdrawal/charge columns map
to `amount`; credit/balance columns are `_ignore`d at parse time. Income is
identified downstream by merchant keywords (`salary`, `credit`, `income`,
`refund`, `cashback`) for forecast eligibility.

## 6. Ingestion pipeline specifics

- **CSV:** alias-driven column canonicalization, BOM stripping, per-row
  recovery (bad rows become warnings, not aborts).
- **PDF:** `pdfplumber` `extract_tables()` per page; date/amount regex
  validation; 10 MB and 100-page caps; duplicate canonical fields resolved
  debit-first.
- **Password-protected PDF:** `pdfplumber.open(..., password=...)`;
  `PDFPasswordIncorrect` maps to `PASSWORD_REQUIRED` (no password given) or
  `PASSWORD_INCORRECT` (wrong password); the frontend prompts and retries
  per file, so passwords never leak across files in a multi-file batch.
- **Multi-statement ingestion:** the uploader posts files one by one;
  per-file errors are isolated; each file's name becomes every parsed
  transaction's `source_file`.
- **Dedup + source tracking:** the unique index makes re-uploading the same
  statement a no-op (`skipped` count) and makes "distinct source files" a
  reliable eligibility signal — same-file re-uploads cannot create additional
  source eligibility.

## 7. Categorization

`src/categorization/categorizer.py`: sklearn `Pipeline` of
`TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4), max_features=10000,
sublinear_tf=True)` + `LogisticRegression(C=5.0, class_weight="balanced",
max_iter=1000)` over merchant names. Canonical categories: Groceries,
Utilities, Entertainment, Dining, Transport, Healthcare, Shopping,
Subscriptions, Other, Uncategorized. **Confidence threshold 0.60** — below
it, or on any pipeline error, the transaction gets category `Other` with
`needs_review=True` and a WARNING log (merchant + traceback). The model
artifact loads via joblib (`CATEGORIZER_MODEL_PATH`); if absent, ingestion
proceeds uncategorized (`needs_review_count=None` in the response).

## 8. Anomaly detection

`IsolationForest(contamination=0.05, random_state=42)` on the feature matrix
`[amount, label-encoded category]`. `fit_and_score(store)` refits on every
ingest once ≥10 transactions are stored and writes `is_anomaly` /
`anomaly_score` back to SQLite. Known weakness: normalized scores are
near-zero (rank poorly); the boolean flag is what the API and dashboard rely on.

## 9. Forecasting

Pure-NumPy **EWMA (α=0.3) + linear trend** (slope via `np.polyfit` on the
second half of daily totals; 95% CI = ±1.96 × residual std; floors at 0).
`forecast_category` needs ≥14 distinct days of history. **Aggregate
eligibility (both rolling and next-month):**

1. **≥2 distinct calendar months** of expense history;
2. **≥14 distinct expense days**;
3. **≥2 distinct statement source files** among eligible expense transactions.

Income (merchant keyword heuristic) is **excluded** from eligibility and from
the expense totals. `forecast_aggregate_next_month` returns one
`ForecastPoint` per day of the next complete calendar month
(`next_calendar_month_range` handles year rollover and leap Februaries).
All guards raise `ValueError` → HTTP 422 with an actionable message.
These rules are verified correct and must not be changed casually.

## 10. Vector retrieval and chatbot (src/agent)

- **VectorStore** embeds `"{merchant} {category} {amount} {date}"` with
  `all-MiniLM-L6-v2` (384-d, CPU); cosine similarity search; persisted to
  `vector_store.npy` + `vector_store_metadata.json` under
  `CHROMA_PERSIST_DIR`. Corrupt persistence resets to empty **with a
  WARNING log**; re-ingest is the recovery path.
- **FinancialAgent** deliberately avoids LangChain's `AgentExecutor`
  (langchain-groq 0.1.x + multi-tool schemas hit a known Groq 400 bug).
  Loop: (1) dispatch prompt asks the LLM to pick one tool and reply with a
  single JSON object (`json_mode` + `reasoning_format="hidden"` for the
  reasoning model); (2) the Python tool runs directly; (3) the result is
  injected and the LLM writes a 1–3 sentence answer. Groq model:
  `openai/gpt-oss-20b`, temperature 0. Input capped at 400 chars, tool
  output at 800, per-session history 3 turns.
- **Scope gate:** non-finance questions get a canned out-of-scope response
  (short referential follow-ups are allowed when the session already has
  financial context).
- **Graceful degradation:** without a valid `LLM_API_KEY`
  (env var name — it holds a Groq key, obtained from console.groq.com) the
  agent fails over to deterministic messages; ingestion, analytics,
  forecasting and anomaly detection never depend on the LLM.

## 11. Dependencies and configuration

- Pinned runtime deps in `requirements.txt` (see the version table in
  `FINAL_PROJECT_STATUS.md`); `pdfplumber==0.10.4` is pinned because 0.11.x
  breaks password-PDF handling.
- `src/config.py` requires `SQLITE_DB_PATH`, `CHROMA_PERSIST_DIR`,
  `EMBEDDING_MODEL_NAME`, `LLM_API_KEY` at startup (fail-fast). Optional:
  `LOG_LEVEL` (default INFO), `CATEGORIZER_MODEL_PATH`,
  `CSV_UPLOAD_DIR` (default `data/raw`), and `CORS_ALLOW_ORIGINS`
  (loopback default — see §3). Dead `PROPHET_*` settings were removed and
  the forecaster docstrings now list all three eligibility guards.
- Frontend: `FINSIGHT_API_URL` (default `http://127.0.0.1:8000`).
- `.env` is git-ignored; never commit credentials, DBs, or model artifacts.

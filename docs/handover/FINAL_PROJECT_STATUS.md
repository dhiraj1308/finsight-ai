# FINAL_PROJECT_STATUS.md
# FinSight AI — Final Project Status
Date: 2026-12-11 · Repository: `C:\Users\P Dhiraj\OneDrive\projects\finsight-ai` · GitHub: `dhiraj1308/finsight-ai`

---

## 1. Project purpose / problem statement

Most people do not understand their own financial behavior. Bank and credit-card
statements are unstructured (CSV exports and PDF statements with wildly different
layouts), and analyzing them manually is time-consuming. FinSight AI automates the
whole loop for a single local user:

1. **Ingest** CSV and PDF statements (including password-protected PDFs and
   multiple statements at once), with duplicate prevention and source-file tracking.
2. **Categorize** every transaction with a TF-IDF + LogisticRegression model
   (low-confidence predictions flagged for review).
3. **Detect anomalies** with an Isolation Forest.
4. **Forecast** next-month total expense spending (guarded by strict eligibility
   conditions on history quality).
5. **Converse** with the data through a tool-using LLM agent (Groq) grounded in
   semantic (RAG) retrieval over the user's own transactions.
6. **Visualize** everything in a Streamlit dashboard.

---

## 2. Current architecture (summary)

- **Backend** — FastAPI app (`src/api/app.py`) with a `lifespan` that builds all
  heavy components once at startup and stores them in `app.state.components`
  (`AppComponents`: TransactionStore, VectorStore, Categorizer, AnomalyDetector,
  Forecaster, FinancialAgent). Routers under `src/api/routers/` (health,
  transactions, anomalies, forecast, chat, ingest); shared post-parse pipeline in
  `src/api/services/ingest_service.py`.
- **Frontend** — Streamlit (`src/frontend/app.py`) with eight views (Dashboard,
  Upload, Transactions, Analytics, Forecast, Anomalies, Chat, Settings) that talk
  to the backend through a retrying `requests`-based `APIClient`
  (`src/frontend/services/api.py`, default base URL `http://127.0.0.1:8000`,
  overridable via `FINSIGHT_API_URL`).
- **Storage** — SQLite (`src/ingestion/transaction_store.py`, unique index
  `uq_transaction(date, merchant, amount, source_file)` for dedup) plus a NumPy
  cosine-similarity vector store (`src/api/vector_store.py`,
  `all-MiniLM-L6-v2` embeddings, persisted as `.npy` + metadata JSON).

Full detail: see `ARCHITECTURE_AND_CODEBASE_GUIDE.md`.

## 3. Tech stack — ACTUAL installed versions (venv, verified via pip)

| Package | Version | Role |
|---|---|---|
| Python | 3.12 | Runtime |
| fastapi | 0.110.0 | Backend framework |
| uvicorn | 0.27.1 | ASGI server |
| pydantic | 2.13.4 (core 2.46.4) | Request/response validation |
| python-multipart | 0.0.9 | File upload parsing |
| requests | 2.34.2 | Streamlit → API client |
| pandas | 2.2.0 | Forecast aggregation |
| numpy | 1.26.4 | EWMA forecaster, vector math |
| scikit-learn | 1.4.0 | Categorizer (TF-IDF + LR), IsolationForest |
| joblib | 1.5.3 | Model save/load |
| pdfplumber | 0.10.4 (pinned) | PDF table extraction (0.11.x breaks password-PDF handling) |
| groq | 0.37.1 (langchain-groq 0.1.10 present, unused at runtime) | LLM client |
| sentence-transformers | 2.7.0 | Embeddings |
| streamlit | 1.39.0 | Dashboard |
| httpx | 0.27.2 | Test client |
| pytest | 8.2.0 (+ pytest-mock 3.12.0, hypothesis 6.112.2) | Test suite |
| Faker | 24.0.0 | Synthetic statement generation |
| reportlab 4.1.0 / pypdf 4.1.0 | — | PDF fixture generation (scripts only) |

**Not in production use** (despite older docs): ChromaDB, LangChain (the agent uses
direct Groq dispatch, not `AgentExecutor`), Prophet/statsmodels (forecasting is a
pure-NumPy EWMA + linear-trend algorithm).

## 4. Implemented features (all covered by the passing suite)

- CSV ingestion with column-alias mapping, BOM handling, per-row error recovery.
- PDF ingestion (pdfplumber table extraction, 10 MB / 100-page caps) including
  **password-protected PDFs** (`PASSWORD_REQUIRED` / `PASSWORD_INCORRECT` flows)
  and **multi-statement uploads** with per-file error isolation.
- **Deduplication** via the SQLite unique index; re-uploading the same file
  increments `skipped`, never double-counts.
- **Source-file tracking** — every transaction carries `source_file`; the
  forecast eligibility uses distinct source files.
- **Categorization** (TF-IDF char n-grams (2,4) + LogisticRegression,
  confidence threshold 0.60, fallback category `Other` + `needs_review=True`
  with warning logging on pipeline errors).
- **Anomaly detection** (Isolation Forest, contamination 0.05, minimum 10
  stored transactions before it runs).
- **Forecasting** — per-category and aggregate EWMA forecasts, plus
  next-calendar-month aggregate forecast with the three eligibility guards
  (see the architecture guide).
- **Vector retrieval** (semantic search over transaction texts) and the
  **finance chatbot** with a finance-keyword scope gate, 6 tools, session
  history (3 turns), and graceful degradation without LLM credentials.
- **Streamlit dashboard** — KPIs, uploads, transaction browsing/filtering,
  analytics, forecast charts, anomaly list, chat, settings; backend health
  indicator; errors displayed, never silently swallowed.
- **Security hardening** — loopback-only CORS with `CORS_ALLOW_ORIGINS`
  override, 10 MB upload cap enforced before body buffering, generic `/chat`
  500 detail, transaction/LLM content logged at DEBUG only.

## 5. Current status

- **Branch:** `feature/streamlit-dashboard`, HEAD `42436d7` (plus the docs
  commit adding this handover set), pushed; remote in sync.
- **Tests:** **555 passed, 0 failed, 0 errors** (baseline before repair: 537).
- **Runtime checks:** app import OK, uvicorn import OK, TestClient smoke
  (health / ingest / transactions / forecast) OK, `pip check` clean,
  `git diff --check` clean.
- **External integrations NOT verified:** real bank statements (fixtures only)
  and live Groq LLM calls (chatbot tested with a stubbed provider).

## 6. Git / PR #1 status

- Remote `origin` → `github.com/dhiraj1308/finsight-ai`; default branch `master`
  (`origin/master` @ `4644562` at time of writing).
- **PR #1** — open, head `feature/streamlit-dashboard` @ `42436d7` (will
  include the docs commit once pushed), base `master`. No comments; no CI
  checks configured. **Merge status: pending — merge to `master` is authorized
  and is performed by the orchestrator**, not in this step.

See `GIT_AND_GITHUB_HISTORY.md` for the full commit chain.

## 7. Known limitations

1. **Categorizer production model** — `categorizer.joblib` was pickled under
   sklearn 1.8.0 while the venv runs 1.4.0; the production-model test is
   skipped/mismatched. Retrain under 1.4.0 before trusting live predictions.
   The model was trained on synthetic merchant names, so real-world accuracy
   is expected to be poor (`Other` + `needs_review` is the designed fallback).
2. **PDF parsing** works on table-structured PDFs (like the generated
   fixtures). Scanned/image-only PDFs yield no text; real bank layouts are
   unverified.
3. **Anomaly scores** are near-zero after normalization (ranking is weak);
   the `is_anomaly` boolean is reliable.
4. **Unauthenticated local design** — safe only as a loopback deployment.
   Exposing the API to a network requires auth + TLS first.
5. **Vector store** is O(n) on lookup and rewrites the full `.npy` per
   indexing batch; fine at demo scale, not at 100k transactions.
6. **No CI** configured on GitHub; the test suite runs locally only.

## 8. Remaining work

- Merge PR #1 into `master` (orchestrator) and verify the final GitHub state.
- Retrain the categorizer under the pinned sklearn 1.4.0.
- Live-LLM verification (set `LLM_API_KEY`, smoke-test the chatbot).
- Optional: GitHub Actions CI, deployment packaging (see
  `NEXT_STEPS_AND_COMPLETION_PLAN.md`).

## 9. How to run

All commands from the repository root with the project venv
(`venv\Scripts\python`).

```powershell
# 1. Backend (terminal 1) — starts on http://127.0.0.1:8000
venv\Scripts\python.exe -m uvicorn src.api.app:app

# 2. Dashboard (terminal 2) — opens http://localhost:8501
venv\Scripts\python.exe -m streamlit run src/frontend/app.py

# 3. Tests
venv\Scripts\python.exe -m pytest
```

Requires a `.env` (copy `.env.example`) with `SQLITE_DB_PATH`,
`CHROMA_PERSIST_DIR`, `EMBEDDING_MODEL_NAME`, and `LLM_API_KEY` (the app fails
fast at startup if any required variable is missing). Without a valid
`LLM_API_KEY` the chatbot degrades gracefully; ingestion, analytics,
forecasting and anomaly detection work regardless.

# CHATGPT_HANDOVER.md
# FinSight AI — Self-Contained Briefing for an AI Assistant (Zero Context)
Read this file first; it assumes no prior knowledge of the project.

---

## 1. What FinSight AI is

A local-first personal finance intelligence platform (Python 3.12). It ingests
bank/credit-card statements (CSV and PDF, including password-protected PDFs
and multiple statements at once), stores them in SQLite with duplicate
prevention, auto-categorizes transactions with a machine-learning model,
flags anomalies, forecasts next-month spending, and answers natural-language
financial questions through a tool-using LLM agent (Groq) with semantic
retrieval over the user's own transactions. A Streamlit dashboard presents
everything. Repository: `github.com/dhiraj1308/finsight-ai`.

## 2. What is implemented (complete)

- Ingestion: CSV (alias mapping, BOM, per-row recovery), PDF
  (`pdfplumber`, 10 MB/100-page caps), password-protected PDF flow
  (`PASSWORD_REQUIRED` / `PASSWORD_INCORRECT`, frontend prompt + retry),
  multi-file batches with per-file isolation.
- SQLite storage with dedup (unique index) and `source_file` tracking.
- Categorization: TF-IDF char-ngram (2,4) + LogisticRegression, confidence
  threshold 0.60, low-confidence/unparseable → category `Other` +
  `needs_review=True` (errors logged as warnings).
- Anomaly detection: IsolationForest (contamination 0.05), refit after each
  ingest once ≥10 transactions exist.
- Forecasting: pure-NumPy EWMA (α=0.3) + linear trend; per-category,
  rolling aggregate, and next-calendar-month aggregate endpoints.
- Vector retrieval + chatbot: `all-MiniLM-L6-v2` embeddings, NumPy cosine
  search; agent picks one of six tools via a JSON dispatch call, executes
  it in Python, synthesizes a 1–3 sentence answer; per-session 3-turn
  history; finance-keyword out-of-scope gate; degrades gracefully without
  LLM credentials.
- FastAPI backend (lifespan-loaded shared components) + Streamlit frontend
  (Dashboard, Upload, Transactions, Analytics, Forecast, Anomalies, Chat,
  Settings) with a retrying typed API client.
- Security hardening: loopback CORS (env-overridable), 10 MB upload cap
  enforced before body buffering, generic 500 detail on /chat,
  DEBUG-level transaction/LLM logging.

## 3. How the system works internally

1. **Upload** → `POST /ingest` (multipart; optional `password` form field).
   The router validates extension, enforces the size cap (Content-Length
   pre-check; bounded 1 MB chunked reads), parses (CSV via a temp file under
   `data/raw`, PDF from memory).
2. **`IngestService.process`** assigns `source_file`, runs the categorizer,
   inserts into SQLite (duplicates counted as `skipped` via the unique
   index), incrementally indexes new transactions into the vector store,
   refits anomalies (≥10 txns), returns
   `{ingested, skipped, warnings, anomalies_detected, needs_review_count}`.
3. **Amounts are expense-positive**: debit/withdrawal columns map to
   `amount`; credit/balance columns are ignored at parse time. Income for
   forecasting is identified by merchant keywords (salary, credit, income,
   refund, cashback).
4. **Forecast eligibility (aggregate)**: ≥2 distinct expense calendar
   months, ≥14 distinct expense days, ≥2 distinct statement source files
   among eligible expense transactions; income excluded; forecast dates
   are exactly the days of the next complete calendar month. Same-file
   re-uploads cannot add source eligibility (dedup key includes
   `source_file`).
5. **Chat** → `POST /chat` `{message, session_id}`. The agent's dispatch
   prompt asks the Groq model (`openai/gpt-oss-20b`, temperature 0, JSON
   mode with `reasoning_format="hidden"`) to pick one tool and return a
   JSON object; the tool runs in Python; the result is injected into an
   answer prompt. Non-finance questions get a canned refusal. Without a
   valid key the agent returns deterministic fallback messages — the rest
   of the app never depends on the LLM.
6. **Dashboard** reads only the REST API (default
   `http://127.0.0.1:8000`, override `FINSIGHT_API_URL`); a health chip
   polls `GET /health`; API errors render as visible `st.error` panels.

## 4. Verified repo state (as of this handover)

- Branch `feature/streamlit-dashboard`; HEAD `42436d7` plus the docs commit
  that added these six final handover documents; pushed and verified against
  `origin` (`git ls-remote` tip matches).
- Tests: **555 passed / 0 failed / 0 errors** (baseline at the start of the
  repair: 537). `pip check` clean, app import OK, TestClient smoke OK,
  `git diff --check` clean.
- Repair commit chain on the branch: `3232c53` (log swallowed categorizer/
  vector-store errors), `6871c75` (open-ended date ranges + category+date
  in `GET /transactions`, 422 on lone invalid date), `d5b4bc2` (security
  hardening), `17aeac3` (docs/config alignment), `a202b57` (upload cap
  before buffering), `42436d7` (handover reports), then the docs commit.
  `d5b4bc2` replaces the contaminated `9f1f64a` (one `.agents/` scratch
  file) — the chain was rebuilt **before** any push, so remote history was
  never affected.

## 5. Key design decisions (do not casually reverse)

- **SQLite dedup keyed by source file** — `(date, merchant, amount,
  source_file)` unique index; re-uploads are no-ops, and distinct source
  files are the forecast eligibility signal.
- **Three forecast eligibility conditions** — 2 calendar months, 14 expense
  days, 2 source files; income excluded; next-calendar-month dates.
- **Expense-positive amounts** — debits positive, credits ignored.
- **Category `Other` fallback** with `needs_review=True` below 0.60
  confidence or on model errors (logged as warnings, never silent).
- **Local-first security posture** — unauthenticated loopback API on
  purpose; CORS loopback-only with `CORS_ALLOW_ORIGINS` override; no auth
  until a network-facing deployment is deliberately designed.
- NumPy vector store (not ChromaDB), pure-NumPy forecaster (not Prophet),
  direct Groq dispatch (not LangChain AgentExecutor — known Groq 400 bug
  with multi-tool schemas).

## 6. Known bugs / limitations

- **No known open defects.** Unverified areas:
  - Live Groq LLM calls (chatbot tested with a stubbed provider; the real
    API path was never exercised; set `LLM_API_KEY` and smoke-test).
  - Real bank PDFs beyond fixtures (table-structured PDFs only; scanned
    PDFs will yield nothing).
  - The shipped `categorizer.joblib` was pickled under sklearn 1.8.0 while
    the venv runs 1.4.0 — production-model test skipped; retrain.
- Structural limitations: anomaly scores near-zero (only the boolean flag is
  meaningful); in-process chat session history (cleared on restart);
  O(n) vector-store lookup and full-matrix rewrite per indexing batch; no
  CI; no deployment packaging.

## 7. Actual test results

`venv\Scripts\python.exe -m pytest` → **555 passed, 0 failed, 0 errors**
(18 new regression tests added during the repair; nothing skipped that was
not already skipped before, except the pre-existing production-model skip).
`pip check` clean; `git diff --check` clean.

## 8. GitHub branch / merge state

- `origin/feature/streamlit-dashboard` @ `9e49345` (post-merge, kept in sync).
- `origin/master` @ `26ec6c1` — the PR #1 merge commit.
- **PR #1** (`https://github.com/dhiraj1308/finsight-ai/pull/1`): **MERGED**
  into `master` (2026-12-11). Merge commit
  `26ec6c1e1d42779a766d826f2d853d1316218986` ("Merge PR #1: FinSight AI full
  feature set with repair and hardening pass"). Verified via
  `git merge-base --is-ancestor` that feature tip `9e49345` is contained in
  `master`. No CI checks were configured on the repository; the local
  555-test suite was the verification basis.

## 9. Exact remaining tasks

1. ~~Merge PR #1 into `master`~~ — **done** (see above).
2. ~~Verify master~~ — **done**: `origin/master` @ `26ec6c1` contains the
   feature tip; PR #1 shows MERGED.
3. Optional: add GitHub Actions CI (pytest on push).
4. Optional: production deployment packaging; live LLM (Groq) verification
   with a real `LLM_API_KEY`; retrain/re-pickle `categorizer.joblib` under the
   installed sklearn version.
4. Optional: deployment packaging.
5. Live-LLM verification (set `LLM_API_KEY`, smoke-test the chatbot).
6. Retrain the categorizer under sklearn 1.4.0.

## 10. Recommended next action

**Merge PR #1 into `master` after confirming checks, then verify master**
(`git ls-remote origin master`; PR shows "Merged"). Everything else
(categorizer retrain, live LLM smoke test, CI) follows after the merge.

## 11. Commands to reproduce the environment

```powershell
git clone https://github.com/dhiraj1308/finsight-ai.git
cd finsight-ai
git fetch origin
git checkout feature/streamlit-dashboard   # or master after the merge
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env                     # fill in LLM_API_KEY (Groq)
venv\Scripts\python.exe -m pytest          # expect 555 passed
# Terminal 1:                                Terminal 2:
venv\Scripts\python.exe -m uvicorn src.api.app:app
venv\Scripts\python.exe -m streamlit run src/frontend/app.py
# Backend: http://127.0.0.1:8000 (docs at /docs); dashboard: http://localhost:8501
```

## 12. Mistakes to avoid

- **Do not stage `.agents/`** (untracked prior-agent artifacts; never
  `git add -A`) and do not commit venv, databases, model backups, or `.env`.
- **Do not rewrite pushed history** (no force-push, no rebase of
  `origin/feature/streamlit-dashboard` or `master`).
- **Do not weaken tests** (no removed assertions, skips, or deselects to
  get green).
- **Do not change the forecast eligibility rules** (2 months / 14 expense
  days / 2 source files, income excluded, next-calendar-month dates) or
  the expense-positive amount convention.
- **Do not expose the API to a network** without adding authentication and
  TLS; do not widen CORS beyond what `CORS_ALLOW_ORIGINS` deliberately
  allows.
- Do not "fix" the `Other`/`needs_review` categorizer fallback, the SQLite
  dedup key, or the direct-dispatch agent (LangChain AgentExecutor
  reintroduction hits a known Groq bug).
- Never print or commit the API key or any token.

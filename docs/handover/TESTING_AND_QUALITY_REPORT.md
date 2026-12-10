# TESTING_AND_QUALITY_REPORT.md
# FinSight AI — Testing and Quality Report
Branch: `feature/streamlit-dashboard` · Repair range `b9ef141` → `42436d7` (+ docs commit).

---

## 1. Final results

| Metric | Baseline | Final |
|---|---|---|
| Passed | 537 | **555** |
| Failed | 0 | **0** |
| Errors | 0 | **0** |

Net: **+18 regression tests** for the defect fixes below. No existing test was
removed, weakened, skipped, or deselected. One pre-existing skip
(production categorizer model, sklearn-version mismatch) predates the repair
work and was untouched.

Runtime checks (final chain, all green):
- App import (`from api.app import app`) — OK.
- Uvicorn import — OK.
- TestClient smoke: `GET /health`, `POST /ingest`, `GET /transactions`,
  `GET /forecast/aggregate/next-month` — OK.
- `pip check` — clean (no dependency conflicts).
- `git diff --check` — clean (no whitespace/conflict-marker issues).

## 2. Defects found and fixed (root causes)

### 2.1 Silent failure / observability (commit `3232c53`)
- **`Categorizer.predict()` bare `except Exception`** silently degraded every
  prediction to `Other`/`needs_review` with no trace. **Root cause:** broad
  exception swallow without logging. **Fix:** WARNING log (merchant +
  traceback) before the unchanged fallback. Regression tests: caplog tests
  for categorizer fallback and corrupt vector-store load.
- **`VectorStore._load()` swallowed corruption** and reset to an empty store
  with no log. **Fix:** WARNING naming the persist dir (reset behavior kept —
  it is the designed recovery). Root cause: same pattern — invisible failure.

### 2.2 API contract / correctness (commit `6871c75`)
- **`category` ignored when dates were supplied** in `GET /transactions`:
  the if/elif chain took the date branch and dropped the category filter.
  **Fix:** category applied as a case-insensitive post-filter after the
  date query.
- **A single date bound was silently ignored** (`start_date` alone returned
  everything). **Fix:** `TransactionStore.query_by_date_range` accepts
  `Optional` bounds and builds a dynamic parameterized WHERE clause;
  open-ended ranges now filter correctly. **Deliberate contract change:** a
  lone invalid ISO date now returns **422** instead of being silently
  ignored. Existing two-date callers (including the agent's
  spending-summary tool) are unchanged. Regression tests: integration suite
  for the query params grew from 11 to 16 tests (open-ended bounds,
  boundary inclusivity, category+date combos).

### 2.3 Security hardening (commits `d5b4bc2`, `a202b57`)
- **CORS wildcard `allow_origins=["*"]`** replaced with loopback-only
  defaults (`localhost:8501`, `127.0.0.1:8501`, `localhost:3000`) plus a
  comma-separated `CORS_ALLOW_ORIGINS` env override that can never produce a
  wildcard. Safe because the Streamlit frontend calls the API from Python.
  Regression tests: `tests/unit/test_cors_config.py`.
- **Unbounded upload buffering:** the router read the whole body before any
  size check. **Fix (`a202b57`):** a declared `Content-Length` above the
  10 MB cap (+64 KB multipart allowance) is rejected without reading the
  body; chunked requests are read in bounded 1 MB chunks and aborted as soon
  as the cap is exceeded. Peak exposure ~10 MB + 1 MB. Regression tests:
  upload-cap suite including a chunked no-Content-Length oversized upload.
- **`/chat` 500 leaked raw exception text** (`detail=f"Agent error: {exc}"`).
  **Fix:** fixed generic detail, full `exc_info` kept server-side. One chat
  test rewritten (it previously asserted the leaked text). Regression tests
  confirm no exception text reaches the client.
- **Transaction/LLM content at INFO level** (question, answer, tool args
  and results containing merchant+amount). **Fix:** demoted to DEBUG; a
  content-free "received question" INFO line remains. Regression tests
  assert the INFO line carries no content.

### 2.4 Documentation / config accuracy (commit `17aeac3`)
- **README tech stack listed ChromaDB, LangChain, Prophet** — none in
  production (vector store is NumPy; the agent dispatches Groq directly;
  forecasting is pure NumPy). **Fix:** README corrected (actual stack,
  running instructions, local-only security note).
- **Dead `PROPHET_*` config stubs** in `src/config.py` / `.env.example`.
  **Fix:** removed; `CORS_ALLOW_ORIGINS` documented instead;
  `tests/unit/test_config.py` updated to assert the removal.
- **Forecaster docstrings** now list all three eligibility guards explicitly
  (docstring-only; guard logic and math were verified correct and untouched).

### 2.5 Verified clean (explicitly not defects)
Domain model; CSV/PDF/password-PDF parsing; multi-file upload with password
isolation; dedup unique index; source-file tracking; anomaly detector;
forecast eligibility (14 expense days, 2 calendar months, 2 source files,
income excluded, next-calendar-month dates, same-file re-uploads not
double-counted); agent tool registry/dispatch/out-of-scope gate; graceful
no-credential degradation; frontend API client retry/typed errors; dashboard
KPIs and error display; scripts; `.gitignore`.

## 3. Test-count growth per repair batch

| Batch (commit) | New/changed tests | Suite after |
|---|---|---|
| Silent-failure logging (`3232c53`) | +2 caplog tests | 539 |
| `/transactions` contract (`6871c75`) | 11 → 16 integration tests | 544 |
| Security hardening (`d5b4bc2`) | +2 upload-cap, +4 CORS, +3 agent log-privacy, +2 chat 500-leak; 1 chat test rewritten | 554 |
| Docs/config alignment (`17aeac3`) | config test updated | 554 |
| Streamed upload cap (`a202b57`) | +1 chunked oversized-upload test | 555 |

## 4. External integrations NOT verified

- **Real bank statements** — no genuine bank PDF/CSV was ingested; parsing is
  verified only against generated/fixture files (see
  `2026-12-11-04-fixture-verified-features.md`).
- **External LLM (Groq) live calls** — the chatbot, tools, retrieval and
  out-of-scope handling were tested with a stubbed/deterministic provider.
  Graceful degradation without credentials is verified; successful live
  calls are not. (The Groq request/response path in
  `FinancialAgent._call_llm` — model `openai/gpt-oss-20b`,
  `reasoning_format="hidden"` in JSON mode — has not been exercised against
  the real API in this workflow.)

## 5. Remaining risks as observed

1. **Categorizer production model vs venv sklearn** — artifact pickled under
   sklearn 1.8.0, venv has 1.4.0; production-model test is skipped. Retrain
   before trusting live predictions.
2. **Real-PDF parsing gap** — table-structured PDFs only; scanned/image
   PDFs will yield nothing; untested against real bank layouts.
3. **No CI** — the 555-test suite is a local result; GitHub has no checks
   configured, so nothing re-validates master after the merge.
4. **Unauthenticated local API** — by design, but a deployment mistake
   (network exposure) would be immediately exploitable.
5. **Anomaly score normalization** produces near-zero values; only the
   boolean `is_anomaly` is meaningful today.
6. **Session history is in-process only** — a uvicorn restart clears chat
   context; multi-worker deployments would break session affinity.

## 6. Commands to reproduce

```powershell
venv\Scripts\python.exe -m pytest                      # full suite (555 tests)
venv\Scripts\python.exe -m pip check                   # dependency consistency
venv\Scripts\python.exe -c "from api.app import app"   # app import (cwd src or via pytest path setup)
git diff --check                                       # whitespace/conflict markers
```

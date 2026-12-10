# NEXT_STEPS_AND_COMPLETION_PLAN.md
# FinSight AI — Next Steps and Completion Plan
Branch: `feature/streamlit-dashboard` @ `42436d7` (+ docs commit) · 555/555 tests green.

---

## 1. Completion state

### Complete (verified by the passing suite and runtime checks)
- Ingestion: CSV, PDF, password-protected PDFs, multi-statement uploads.
- Deduplication (SQLite unique index) and source-file tracking.
- Categorization (TF-IDF + LR, `Other`/`needs_review` fallback).
- Anomaly detection (Isolation Forest).
- Forecasting (per-category, rolling aggregate, next-calendar-month
  aggregate with the three eligibility guards).
- Chatbot (tool dispatch, retrieval, out-of-scope gate, graceful
  no-credential degradation).
- Streamlit dashboard (all eight views, health indicator, visible errors).
- Security hardening (loopback CORS + override, 10 MB pre-buffering upload
  cap, generic 500 detail, DEBUG-level content logs).
- Tests: 555 passed / 0 failed (baseline 537).

### Partially complete
- **Handover / PR merge in progress** — the six final handover documents
  (this set) are committed and pushed; PR #1 merge is authorized but not yet
  performed.

### Incomplete / remaining
1. **PR #1 merge into `master`** (orchestrator) + verification of the final
   GitHub state.
2. **Optional CI** — no GitHub Actions workflows exist.
3. **Deployment packaging** — no container/installer; run-from-venv only.
4. **Live LLM verification** — Groq calls never exercised against the real
   API.

## 2. Prioritized next tasks

| # | Task | Why | Effort |
|---|---|---|---|
| 1 | Merge PR #1 into `master`, verify `git ls-remote origin master` and the PR shows Merged | Closes the repair objective | minutes |
| 2 | Set `LLM_API_KEY` (Groq key) in `.env` and smoke-test 5–10 real chatbot questions (tool dispatch, retrieval, out-of-scope) | The only unverified user-facing feature | ~30 min |
| 3 | Retrain the categorizer under the pinned sklearn 1.4.0 (`python -m scripts/train_categorizer` path or the training script; re-run `tests/unit/test_categorizer.py`) | The shipped model is version-mismatched and trained on synthetic merchants | ~1 h |
| 4 | Ingest one real statement per bank of interest; confirm extraction, dedup, source tracking | Real-PDF layouts unverified | ~1 h |
| 5 | Add minimal GitHub Actions CI (venv, `pip install -r requirements.txt`, `pytest`) | The 555-test suite currently runs only locally | ~2 h |
| 6 | Deployment packaging (requirements pinning already done; optionally a Dockerfile or a run script) | Delivery polish | optional |

## 3. Required credentials

- **`LLM_API_KEY`** (the env var name used by `src/agent/agent.py`) — a Groq
  API key from https://console.groq.com. This is the only credential needed
  for the live chatbot. (Note: the key is named `LLM_API_KEY`, not
  `GROQ_API_KEY`; it is read from the environment/`.env` and never
  committed.) No other external credentials are required — embeddings,
  storage, and everything else run locally.

## 4. Deployment requirements

- Python 3.12 venv, `pip install -r requirements.txt` (pdfplumber must stay
  at 0.10.4).
- A `.env` with the four required variables
  (`SQLITE_DB_PATH`, `CHROMA_PERSIST_DIR`, `EMBEDDING_MODEL_NAME`,
  `LLM_API_KEY`); the app fails fast without them.
- Two processes: `uvicorn src.api.app:app` (backend, port 8000) and
  `streamlit run src/frontend/app.py` (dashboard, port 8501). Set
  `FINSIGHT_API_URL` if the backend is not on `127.0.0.1:8000`.
- **Local-only by design.** Before any network exposure, add authentication
  and TLS, and re-review the CORS settings — the current posture
  (unauthenticated, loopback CORS) is only safe on the user's own machine.
- Data directory (`data/`) must be writable; first run downloads the
  `all-MiniLM-L6-v2` embedding model (needs internet once).

## 5. Recommended final validation (post-merge)

```powershell
git fetch origin
git checkout master && git pull
venv\Scripts\python.exe -m pytest            # expect 555 passed
venv\Scripts\python.exe -m uvicorn src.api.app:app   # terminal 1
venv\Scripts\python.exe -m streamlit run src/frontend/app.py  # terminal 2
# Dashboard: upload a fixture statement, check KPIs/forecast/chat/health.
```
Plus: `pip check`, `git diff --check`, and (once `LLM_API_KEY` is set) the
live chatbot smoke test from task 2.

## 6. What NOT to change (verified-correct invariants)

1. **Forecast eligibility rules** — 2 distinct calendar months, 14 distinct
   expense days, 2 distinct source files, income excluded, next-calendar-month
   dates. These were explicitly verified correct; loosening them produces
   misleading forecasts.
2. **Expense-positive amount convention** — debit/withdrawal columns map to
   `amount`; credit/balance are `_ignore`d. Flipping signs breaks every
   downstream total and the eligibility logic.
3. **Unauthenticated local design** — do not bolt on auth without a design
   review; it breaks the local single-user workflow the security posture is
   built around.
4. Also treat as frozen unless a genuine defect is proven: the SQLite dedup
   key `(date, merchant, amount, source_file)` (same-file re-uploads must
   not create additional source eligibility), the categorizer
   `Other`/`needs_review` fallback, and the agent's direct-dispatch
   architecture (LangChain AgentExecutor reintroduction would hit the known
   Groq tool-schema bug).

## 7. Definition of done (project level)

- PR #1 merged; `master` equals the feature branch.
- Categorizer retrained under sklearn 1.4.0.
- Live chatbot verified with a real Groq key.
- (Optional) CI green on master.

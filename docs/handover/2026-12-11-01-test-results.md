# Handover 1/6 — Test Results: Baseline vs Final

Date: 2026-12-11 · Branch: `feature/streamlit-dashboard` · Repair workflow `wf_b4037c01849c6735`

## Starting state (recorded, verified at audit time)

- Branch: `feature/streamlit-dashboard`, HEAD `b9ef141`
- Remote: `origin` → `github.com/dhiraj1308/finsight-ai`, default branch `master`
- Full suite baseline: **537 passed, 0 failed, 0 errors** (~80 s)
- `pip check` clean; app import (`from api.app import app`) OK; `git diff --check` clean

## Final state

- Full suite: **555 passed, 0 failed, 0 errors** (re-run after history rebuild; orchestrator-verified)
- Net gain: **18 new regression tests**, no test removed, weakened, or skipped
- App import + uvicorn import OK; `pip check` clean; `git diff --check` clean

## Per-repair-batch test growth

| Repair batch (commit) | New/changed tests | Suite after |
|---|---|---|
| Silent-failure logging (`3232c53`) | +2 caplog tests (categorizer fallback, vector-store corrupt load) | 539 |
| /transactions date+category contract (`6871c75`) | 11 → 16 integration tests (open-ended bounds, boundary inclusivity, category+date combos) | 544 |
| Security hardening (`d5b4bc2`) | +2 upload-cap, +4 CORS, +3 agent log-privacy, +2 chat 500-leak; 1 chat test rewritten (previously asserted the leaked text) | 554 |
| Docs/config alignment (`17aeac3`) | `test_config.py` updated to assert `PROPHET_*` removal | 554 |
| Streamed upload cap (`a202b57`) | +1 chunked no-Content-Length oversized-upload test | 555 |

## Tests not run

- Live Groq LLM calls (no credentials available; chatbot tested with stubbed provider).
- Real bank statement ingestion (fixture PDFs only).

## Notes

- One pre-existing skip (production categorizer model test) predates this repair work and was not touched.
- The categorizer sklearn-version mismatch (model pickled under 1.8.0, venv has 1.4.0) was out of scope and surfaced only in the production-model test, not the fixture-based paths.

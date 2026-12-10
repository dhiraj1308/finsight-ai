# Handover 5/6 — External Integrations Not Verified

Date: 2026-12-11

No credentials or real-world artifacts were available for the following, so they were **not** verified end-to-end. No claim is made that they work against live services.

- **Groq LLM (live calls)** — the finance chatbot, tool execution, retrieval, and out-of-scope handling were tested with a stubbed/deterministic LLM provider. The real Groq API path (model name, request/response shape, rate limits, error surfaces) was not exercised. Graceful degradation when `GROQ_API_KEY` is absent is verified; successful live calls are not.
- **Real bank statements** — no genuine bank PDF or CSV was ingested. Real-world layouts (multi-column statements, non-English banks, scanned/image-only PDFs) may expose parsing gaps that fixtures do not. Scanned PDFs in particular are expected to yield no text and are not a tested path.
- **Production categorizer model accuracy** — see Handover 4; the shipped model artifact is version-mismatched against the venv's sklearn, so live prediction quality is unverified.
- **Network-facing deployment** — the app is verified only as a local loopback deployment (uvicorn + Streamlit on localhost). Reverse-proxy, HTTPS, multi-user, and authenticated deployments are unverified and the current design explicitly assumes single-user local use.
- **GitHub CI checks on the merge** — handled by the orchestrator after this handover; not part of this step.

## Recommended before trusting in production

1. Retrain the categorizer under the pinned sklearn version and re-run `tests/unit/test_categorizer.py`.
2. Ingest one real statement per bank of interest and confirm extraction, dedup, and source tracking.
3. Set `GROQ_API_KEY` and smoke-test the chatbot with 5–10 real questions, confirming tool dispatch and out-of-scope handling.

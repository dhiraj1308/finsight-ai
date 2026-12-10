# Handover 4/6 — Features Verified Only via Fixtures

Date: 2026-12-11

These features are covered by passing automated tests, but the inputs are synthetic fixtures, not production data. Confidence in the logic is high; confidence in behavior against real-world artifacts is unverified.

- **PDF statement ingestion** — parsing and transaction extraction tested against generated/fixture PDFs (`pdfplumber`-extracted text), not real bank statements.
- **Password-protected PDF flow** — the `PasswordRequiredError` → prompt → retry flow and per-file password isolation in multi-file batches are tested with fixture-encrypted PDFs.
- **Multiple-statement ingestion** — multi-file upload, per-file error isolation, and cross-file source tracking verified with fixture CSVs/PDFs named as distinct statement sources.
- **Categorizer production model** — the shipped `categorizer.joblib` was pickled under sklearn 1.8.0 while the venv runs 1.4.0; the production-model test is skipped/mismatched, so the model itself is only fixture-path-verified. Retraining under the pinned sklearn is recommended before trusting live predictions.
- **Forecasting on realistic spend patterns** — eligibility guards (2 sources, 2 months, 14 expense days) and next-calendar-month dates verified on synthetic fixture data with two `statement-*.csv` sources; no real historical statements were run through the pipeline.
- **Anomaly detection** — verified on synthetic outlier fixtures.
- **Vector store round-trip** — embedding persistence/retrieval verified with fixture transactions; no real-scale corpus was indexed.
- **Dashboard** — KPI calculations and error display verified via unit/integration tests against the API test client and fixtures, not through a manually driven Streamlit session with live data.

"""Integration tests: multi-statement upload scenarios through the real HTTP API.

Exercises the forecast eligibility guards (days, months, sources) by uploading
real CSV files through POST /ingest and querying GET /forecast/aggregate and
GET /forecast/aggregate/next-month with real TransactionStore + real Forecaster.

Components that are REAL:
  - TransactionStore  — isolated SQLite under pytest's tmp_path
  - CSVParser         — parses uploaded bytes, keeps CSV category field
  - Forecaster        — the behaviour under test

Components that are MOCKED:
  - VectorStore       — empty indexed_ids frozenset, no-op index()
  - Categorizer       — untrained (_is_trained=False); predict_batch not called
  - AnomalyDetector   — fit_and_score.return_value=0 (uploads exceed 10-txn
                        threshold; bare MagicMock would fail Pydantic int|None)
  - agent             — MagicMock on app.state.components
"""
from __future__ import annotations

import csv
import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# sys.path bootstrap
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# No-op lifespan — skips heavy ML model loading
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _noop_lifespan(app):
    yield


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def _make_client(tmp_path: Path) -> TestClient:
    """Build a TestClient with an isolated SQLite store and mocked ML components."""
    from api.app import app
    from api.dependencies import AppComponents
    from ingestion.transaction_store import TransactionStore
    from categorization.categorizer import Categorizer
    from forecasting.forecaster import Forecaster

    # Ensure the temp upload directory exists (ingest route writes data/raw/<filename>)
    (Path.cwd() / "data" / "raw").mkdir(parents=True, exist_ok=True)

    real_store = TransactionStore(str(tmp_path / "multi_stmt.db"))

    mock_vector_store = MagicMock()
    mock_vector_store.indexed_ids = frozenset()

    untrained_categorizer = Categorizer()
    assert not untrained_categorizer._is_trained

    mock_anomaly_detector = MagicMock()
    mock_anomaly_detector.fit_and_score.return_value = 0

    components = AppComponents(
        store=real_store,
        vector_store=mock_vector_store,
        categorizer=untrained_categorizer,
        anomaly_detector=mock_anomaly_detector,
        forecaster=Forecaster(),
    )

    original_lifespan = app.router.lifespan_context
    app.router.lifespan_context = _noop_lifespan
    try:
        client = TestClient(app, raise_server_exceptions=True)
        components.agent = MagicMock()
        app.state.components = components
    finally:
        app.router.lifespan_context = original_lifespan

    return client


# ---------------------------------------------------------------------------
# CSV helper
# ---------------------------------------------------------------------------

def _make_csv_bytes(rows: list[tuple[str, str, str, str]]) -> bytes:
    """Return UTF-8 CSV bytes with header date,merchant,amount,category."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["date", "merchant", "amount", "category"])
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# CSV data for each scenario
# ---------------------------------------------------------------------------

# S1 — two distinct files, two months, 20 distinct days → forecast eligible
_S1_FILE_A_NAME = "hdfc_statement_aug_2026.csv"
_S1_FILE_A_ROWS = [
    ("2026-08-01", "Big Bazaar",      "450.00", "Groceries"),
    ("2026-08-02", "Swiggy",          "210.00", "Dining"),
    ("2026-08-03", "Uber",            "185.00", "Transport"),
    ("2026-08-05", "Amazon",          "999.00", "Shopping"),
    ("2026-08-10", "Reliance Fresh",  "320.00", "Groceries"),
    ("2026-08-12", "Zomato",          "275.00", "Dining"),
    ("2026-08-15", "HP Petrol",       "500.00", "Transport"),
    ("2026-08-20", "Big Cinemas",     "350.00", "Entertainment"),
    ("2026-08-22", "Swiggy",          "195.00", "Dining"),
    ("2026-08-24", "Amazon",          "750.00", "Shopping"),
]

_S1_FILE_B_NAME = "icici_statement_sep_2026.csv"
_S1_FILE_B_ROWS = [
    ("2026-09-02", "Big Bazaar",      "480.00", "Groceries"),
    ("2026-09-04", "Swiggy",          "230.00", "Dining"),
    ("2026-09-06", "Uber",            "200.00", "Transport"),
    ("2026-09-08", "Amazon",         "1100.00", "Shopping"),
    ("2026-09-11", "Reliance Fresh",  "340.00", "Groceries"),
    ("2026-09-14", "Zomato",          "260.00", "Dining"),
    ("2026-09-17", "HP Petrol",       "520.00", "Transport"),
    ("2026-09-20", "Big Cinemas",     "375.00", "Entertainment"),
    ("2026-09-23", "Swiggy",          "215.00", "Dining"),
    ("2026-09-26", "Amazon",          "820.00", "Shopping"),
]

# S2 — single source, two months, 16 days → source guard fires
_S2_FILE_NAME = "axis_statement_jul_aug_2026.csv"
_S2_ROWS = [
    ("2026-07-28", "Swiggy",          "210.00", "Dining"),
    ("2026-07-29", "Uber",            "185.00", "Transport"),
    ("2026-07-30", "Big Bazaar",      "450.00", "Groceries"),
    ("2026-07-31", "Amazon",          "999.00", "Shopping"),
    ("2026-08-01", "Zomato",          "275.00", "Dining"),
    ("2026-08-02", "Reliance Fresh",  "320.00", "Groceries"),
    ("2026-08-03", "HP Petrol",       "500.00", "Transport"),
    ("2026-08-04", "Big Cinemas",     "350.00", "Entertainment"),
    ("2026-08-05", "Swiggy",          "195.00", "Dining"),
    ("2026-08-06", "Amazon",          "750.00", "Shopping"),
    ("2026-08-07", "Big Bazaar",      "460.00", "Groceries"),
    ("2026-08-08", "Uber",            "190.00", "Transport"),
    ("2026-08-09", "Zomato",          "255.00", "Dining"),
    ("2026-08-10", "HP Petrol",       "510.00", "Transport"),
    ("2026-08-11", "Big Cinemas",     "360.00", "Entertainment"),
    ("2026-08-12", "Swiggy",          "200.00", "Dining"),
]

# S3 — two sources, one month (October) → months guard fires
_S3_FILE_A_NAME = "sbi_statement_oct_2026_a.csv"
_S3_FILE_A_ROWS = [
    ("2026-10-01", "Swiggy",          "210.00", "Dining"),
    ("2026-10-02", "Uber",            "185.00", "Transport"),
    ("2026-10-03", "Big Bazaar",      "450.00", "Groceries"),
    ("2026-10-04", "Amazon",          "999.00", "Shopping"),
    ("2026-10-05", "Zomato",          "275.00", "Dining"),
    ("2026-10-06", "Reliance Fresh",  "320.00", "Groceries"),
    ("2026-10-07", "HP Petrol",       "500.00", "Transport"),
    ("2026-10-08", "Big Cinemas",     "350.00", "Entertainment"),
    ("2026-10-09", "Swiggy",          "195.00", "Dining"),
    ("2026-10-10", "Amazon",          "750.00", "Shopping"),
]

_S3_FILE_B_NAME = "sbi_statement_oct_2026_b.csv"
_S3_FILE_B_ROWS = [
    ("2026-10-15", "Big Bazaar",      "460.00", "Groceries"),
    ("2026-10-16", "Uber",            "190.00", "Transport"),
    ("2026-10-17", "Zomato",          "255.00", "Dining"),
    ("2026-10-18", "HP Petrol",       "510.00", "Transport"),
    ("2026-10-19", "Big Cinemas",     "360.00", "Entertainment"),
    ("2026-10-20", "Swiggy",          "200.00", "Dining"),
]

# S4 — two sources, two months, 11 distinct days → days guard fires
_S4_FILE_A_NAME = "kotak_statement_feb_2026.csv"
_S4_FILE_A_ROWS = [
    ("2026-02-02", "Swiggy",          "210.00", "Dining"),
    ("2026-02-05", "Uber",            "185.00", "Transport"),
    ("2026-02-09", "Big Bazaar",      "450.00", "Groceries"),
    ("2026-02-13", "Amazon",          "999.00", "Shopping"),
    ("2026-02-18", "Zomato",          "275.00", "Dining"),
]

_S4_FILE_B_NAME = "yesbank_statement_mar_2026.csv"
_S4_FILE_B_ROWS = [
    ("2026-03-03", "Reliance Fresh",  "320.00", "Groceries"),
    ("2026-03-08", "HP Petrol",       "500.00", "Transport"),
    ("2026-03-12", "Big Cinemas",     "350.00", "Entertainment"),
    ("2026-03-17", "Swiggy",          "195.00", "Dining"),
    ("2026-03-21", "Amazon",          "750.00", "Shopping"),
    ("2026-03-25", "Big Bazaar",      "460.00", "Groceries"),
]

# S5 — expense file + income-only second file → expense source count stays 1
_S5_FILE_A_NAME = "idbi_statement_jul_aug_2026.csv"
_S5_FILE_A_ROWS = _S2_ROWS  # 16 rows, Jul 28 – Aug 12 (same data as S2)

_S5_FILE_B_NAME = "salary_credits_aug_sep_2026.csv"
_S5_FILE_B_ROWS = [
    ("2026-08-31", "Salary Credit",        "52000.00", "Income"),
    ("2026-08-31", "Refund from Amazon",     "250.00", "Income"),
    ("2026-08-31", "Cashback Reward",        "120.00", "Income"),
    ("2026-09-30", "Salary Credit",        "52000.00", "Income"),
    ("2026-09-30", "Refund from Flipkart",   "180.00", "Income"),
    ("2026-09-30", "Cashback Reward",         "95.00", "Income"),
]

# S6 — duplicate re-upload
_S6_FILE_NAME = "federal_statement_jul_aug_2026.csv"
_S6_ROWS = _S2_ROWS  # 16 rows, same Jul 28–Aug 12 data

# S7 — preservation after second upload
_S7_FILE_A_NAME = "pnb_statement_jun_2026.csv"
_S7_FILE_A_ROWS = [
    ("2026-06-01", "Big Bazaar",      "450.00", "Groceries"),
    ("2026-06-03", "Swiggy",          "210.00", "Dining"),
    ("2026-06-05", "Uber",            "185.00", "Transport"),
    ("2026-06-08", "Amazon",          "999.00", "Shopping"),
    ("2026-06-10", "Reliance Fresh",  "320.00", "Groceries"),
    ("2026-06-13", "Zomato",          "275.00", "Dining"),
    ("2026-06-16", "HP Petrol",       "500.00", "Transport"),
    ("2026-06-19", "Big Cinemas",     "350.00", "Entertainment"),
    ("2026-06-22", "Swiggy",          "195.00", "Dining"),
    ("2026-06-25", "Amazon",          "750.00", "Shopping"),
]

_S7_FILE_B_NAME = "pnb_statement_jul_2026.csv"
_S7_FILE_B_ROWS = [
    ("2026-07-02", "Big Bazaar",      "480.00", "Groceries"),
    ("2026-07-04", "Swiggy",          "230.00", "Dining"),
    ("2026-07-06", "Uber",            "200.00", "Transport"),
    ("2026-07-09", "Amazon",         "1100.00", "Shopping"),
    ("2026-07-11", "Reliance Fresh",  "340.00", "Groceries"),
    ("2026-07-14", "Zomato",          "260.00", "Dining"),
    ("2026-07-17", "HP Petrol",       "520.00", "Transport"),
    ("2026-07-20", "Big Cinemas",     "375.00", "Entertainment"),
    ("2026-07-23", "Swiggy",          "215.00", "Dining"),
    ("2026-07-26", "Amazon",          "820.00", "Shopping"),
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _post_file(client: TestClient, name: str, csv_bytes: bytes):
    return client.post("/ingest", files={"file": (name, csv_bytes, "text/csv")})


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestMultiStatementUploads:

    # ------------------------------------------------------------------
    # S1 — eligible: 2 sources, 2 months, 20 distinct days
    # ------------------------------------------------------------------

    def test_two_files_two_months_14_days_forecast_eligible(self, tmp_path):
        """Two distinct files spanning Aug+Sep 2026 (20 days) → forecast eligible."""
        client = _make_client(tmp_path)

        r1 = _post_file(client, _S1_FILE_A_NAME, _make_csv_bytes(_S1_FILE_A_ROWS))
        assert r1.status_code == 200
        assert r1.json()["ingested"] == 10

        r2 = _post_file(client, _S1_FILE_B_NAME, _make_csv_bytes(_S1_FILE_B_ROWS))
        assert r2.status_code == 200
        assert r2.json()["ingested"] == 10

        resp_agg = client.get("/forecast/aggregate")
        assert resp_agg.status_code == 200, (
            f"Expected 200 from /forecast/aggregate, got {resp_agg.status_code}: {resp_agg.text}"
        )
        body_agg = resp_agg.json()
        assert body_agg["category"] == "Total Expenses"
        assert all(p["yhat"] >= 0 for p in body_agg["points"])

        resp_nm = client.get("/forecast/aggregate/next-month")
        assert resp_nm.status_code == 200, (
            f"Expected 200 from /forecast/aggregate/next-month, got {resp_nm.status_code}: {resp_nm.text}"
        )
        body_nm = resp_nm.json()
        assert body_nm["category"] == "Total Expenses"
        assert all(p["yhat"] >= 0 for p in body_nm["points"])

    # ------------------------------------------------------------------
    # S2 — one source, two months, 16 days → source guard fires
    # ------------------------------------------------------------------

    def test_single_source_two_months_14_days_returns_422_statement_file(self, tmp_path):
        """Single source file spanning Jul+Aug 2026 (16 days) → 422 on source guard."""
        client = _make_client(tmp_path)

        r = _post_file(client, _S2_FILE_NAME, _make_csv_bytes(_S2_ROWS))
        assert r.status_code == 200
        assert r.json()["ingested"] == 16

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 422, (
                f"Expected 422 from {url}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert "statement file" in detail.lower(), (
                f"Expected 'statement file' in detail, got: {detail!r}"
            )

    # ------------------------------------------------------------------
    # S3 — two sources, one month → months guard fires
    # ------------------------------------------------------------------

    def test_two_sources_single_month_returns_422_months(self, tmp_path):
        """Two files both in October 2026 (16 days) → 422 on months guard."""
        client = _make_client(tmp_path)

        r1 = _post_file(client, _S3_FILE_A_NAME, _make_csv_bytes(_S3_FILE_A_ROWS))
        assert r1.status_code == 200

        r2 = _post_file(client, _S3_FILE_B_NAME, _make_csv_bytes(_S3_FILE_B_ROWS))
        assert r2.status_code == 200

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 422, (
                f"Expected 422 from {url}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert "month" in detail.lower(), (
                f"Expected 'month' in detail, got: {detail!r}"
            )

    # ------------------------------------------------------------------
    # S4 — two sources, two months, 11 distinct days → days guard fires
    # ------------------------------------------------------------------

    def test_two_sources_two_months_under_14_days_returns_422_day_guard(self, tmp_path):
        """Two files spanning Feb+Mar 2026 but only 11 distinct days → 422 on days guard."""
        client = _make_client(tmp_path)

        r1 = _post_file(client, _S4_FILE_A_NAME, _make_csv_bytes(_S4_FILE_A_ROWS))
        assert r1.status_code == 200

        r2 = _post_file(client, _S4_FILE_B_NAME, _make_csv_bytes(_S4_FILE_B_ROWS))
        assert r2.status_code == 200

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 422, (
                f"Expected 422 from {url}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert "11" in detail, (
                f"Expected '11' in detail for day-guard message, got: {detail!r}"
            )

    # ------------------------------------------------------------------
    # S5 — income-only second file → expense source count stays 1
    # ------------------------------------------------------------------

    def test_income_only_second_file_is_not_eligible_source(self, tmp_path):
        """Expense file + income-only file → income excluded → expense sources=1 → 422."""
        client = _make_client(tmp_path)

        r1 = _post_file(client, _S5_FILE_A_NAME, _make_csv_bytes(_S5_FILE_A_ROWS))
        assert r1.status_code == 200
        assert r1.json()["ingested"] == 16

        r2 = _post_file(client, _S5_FILE_B_NAME, _make_csv_bytes(_S5_FILE_B_ROWS))
        assert r2.status_code == 200
        assert r2.json()["ingested"] == 6

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 422, (
                f"Expected 422 from {url}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert "statement file" in detail.lower(), (
                f"Expected 'statement file' in detail, got: {detail!r}"
            )

    # ------------------------------------------------------------------
    # S6 — duplicate re-upload
    # ------------------------------------------------------------------

    def test_duplicate_reupload_creates_no_duplicates_and_counts_one_source(self, tmp_path):
        """Same file uploaded twice → no duplicate rows; one source still → 422."""
        client = _make_client(tmp_path)
        csv_bytes = _make_csv_bytes(_S6_ROWS)

        r1 = _post_file(client, _S6_FILE_NAME, csv_bytes)
        assert r1.status_code == 200
        assert r1.json()["ingested"] == 16
        assert r1.json()["skipped"] == 0

        r2 = _post_file(client, _S6_FILE_NAME, csv_bytes)
        assert r2.status_code == 200
        assert r2.json()["ingested"] == 0
        assert r2.json()["skipped"] == 16

        txns = client.get("/transactions").json()
        assert len(txns) == 16, (
            f"Expected 16 transactions after duplicate upload, got {len(txns)}"
        )

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 422, (
                f"Expected 422 from {url}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert "statement file" in detail.lower(), (
                f"Expected 'statement file' in detail, got: {detail!r}"
            )

    # ------------------------------------------------------------------
    # S7 — first statement preserved after second upload
    # ------------------------------------------------------------------

    def test_first_statement_transactions_preserved_after_second_upload(self, tmp_path):
        """Upload file A then file B; file A rows remain; both sources → forecast OK."""
        client = _make_client(tmp_path)

        r1 = _post_file(client, _S7_FILE_A_NAME, _make_csv_bytes(_S7_FILE_A_ROWS))
        assert r1.status_code == 200
        assert r1.json()["ingested"] == 10

        r2 = _post_file(client, _S7_FILE_B_NAME, _make_csv_bytes(_S7_FILE_B_ROWS))
        assert r2.status_code == 200
        assert r2.json()["ingested"] == 10

        txns = client.get("/transactions").json()
        assert len(txns) == 20, (
            f"Expected 20 total transactions, got {len(txns)}"
        )

        sources_a = [t for t in txns if t["source_file"] == _S7_FILE_A_NAME]
        sources_b = [t for t in txns if t["source_file"] == _S7_FILE_B_NAME]
        assert len(sources_a) == 10, (
            f"Expected 10 rows from {_S7_FILE_A_NAME}, got {len(sources_a)}"
        )
        assert len(sources_b) == 10, (
            f"Expected 10 rows from {_S7_FILE_B_NAME}, got {len(sources_b)}"
        )

        for url in ["/forecast/aggregate", "/forecast/aggregate/next-month"]:
            resp = client.get(url)
            assert resp.status_code == 200, (
                f"Expected 200 from {url}, got {resp.status_code}: {resp.text}"
            )
            body = resp.json()
            assert body["category"] == "Total Expenses"
            assert all(p["yhat"] >= 0 for p in body["points"])

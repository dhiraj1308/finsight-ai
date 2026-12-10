"""Integration tests: 10 MB upload cap on POST /ingest.

Security regression coverage: uploads larger than MAX_UPLOAD_BYTES
(10 MB) must be rejected with HTTP 422 for BOTH the CSV and PDF paths,
before any parsing or temp-file writing happens.
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Ensure src/ is importable
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi.testclient import TestClient

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def _noop_lifespan(app):
    yield


def _make_client(tmp_path: Path) -> TestClient:
    """TestClient with an isolated real SQLite store and mocked ML components."""
    from api.app import app
    from api.dependencies import AppComponents
    from ingestion.transaction_store import TransactionStore
    from categorization.categorizer import Categorizer

    components = AppComponents(
        store=TransactionStore(str(tmp_path / "upload_cap.db")),
        vector_store=MagicMock(),
        categorizer=Categorizer(),
        anomaly_detector=MagicMock(),
        forecaster=MagicMock(),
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


class TestIngestUploadCap:
    @pytest.fixture()
    def client(self, tmp_path):
        return _make_client(tmp_path)

    def test_oversized_csv_returns_422(self, client):
        """A CSV just over 10 MB must be rejected with 422 and a size message."""
        # Valid header line + filler to exceed 10 MB
        body = b"date,merchant,amount,category\n" + b"a" * (MAX_UPLOAD_BYTES + 1)

        response = client.post(
            "/ingest",
            files={"file": ("big.csv", body, "text/csv")},
        )

        assert response.status_code == 422, (
            f"Expected 422 for oversized CSV, got {response.status_code}: {response.text}"
        )
        assert "maximum size" in response.json()["detail"], (
            f"Expected size message in detail, got: {response.json()['detail']!r}"
        )

    def test_oversized_pdf_returns_422(self, client):
        """A PDF just over 10 MB must be rejected with 422 before PDF parsing."""
        body = b"%PDF-1.4\n" + b"a" * (MAX_UPLOAD_BYTES + 1)

        response = client.post(
            "/ingest",
            files={"file": ("big.pdf", body, "application/pdf")},
        )

        assert response.status_code == 422, (
            f"Expected 422 for oversized PDF, got {response.status_code}: {response.text}"
        )
        assert "maximum size" in response.json()["detail"], (
            f"Expected size message in detail, got: {response.json()['detail']!r}"
        )

    def test_oversized_chunked_stream_returns_422(self, client):
        """A chunked upload (no Content-Length) over 10 MB must also 422.

        Streams the multipart body in 64 KB chunks so httpx uses chunked
        transfer encoding and no Content-Length header is sent: the cap
        must then be enforced by the bounded read, not the header check.
        """
        boundary = "finsighttestboundary"
        payload = b"%PDF-1.4\n" + b"a" * (MAX_UPLOAD_BYTES + 1)
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="big.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()

        def chunks():
            for i in range(0, len(body), 64 * 1024):
                yield body[i : i + 64 * 1024]

        response = client.post(
            "/ingest",
            content=chunks(),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )

        assert response.status_code == 422, (
            f"Expected 422 for oversized streamed PDF, got {response.status_code}: {response.text}"
        )
        assert "maximum size" in response.json()["detail"], (
            f"Expected size message in detail, got: {response.json()['detail']!r}"
        )

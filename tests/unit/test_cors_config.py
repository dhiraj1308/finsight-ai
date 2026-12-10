"""Unit tests: CORS origin configuration.

Security regression coverage: the app must never register a wildcard
"*" CORS allow-origin. Defaults are loopback-only and the
CORS_ALLOW_ORIGINS environment variable overrides them.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Ensure src/ is importable
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from api.app import app, get_cors_allow_origins


def test_default_cors_origins_are_loopback_only():
    origins = get_cors_allow_origins()
    assert "*" not in origins, f"Wildcard origin must not be default: {origins!r}"
    assert "http://localhost:8501" in origins
    assert "http://127.0.0.1:8501" in origins
    assert "http://localhost:3000" in origins
    assert all(o.startswith("http://localhost") or o.startswith("http://127.0.0.1") for o in origins)


def test_cors_middleware_has_no_wildcard_origin():
    mw = next(m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware")
    origins = mw.kwargs.get("allow_origins")
    assert origins is not None, "CORSMiddleware must set allow_origins"
    assert "*" not in origins, f"Wildcard origin must never be configured: {origins!r}"


def test_cors_origins_env_override():
    with patch.dict(
        "os.environ", {"CORS_ALLOW_ORIGINS": "https://example.com, https://other.example.com"}
    ):
        origins = get_cors_allow_origins()
    assert origins == ["https://example.com", "https://other.example.com"]
    assert "*" not in origins


def test_cors_origins_fall_back_to_defaults_when_env_empty():
    with patch.dict("os.environ", {"CORS_ALLOW_ORIGINS": ""}):
        origins = get_cors_allow_origins()
    assert "http://localhost:8501" in origins
    assert "*" not in origins

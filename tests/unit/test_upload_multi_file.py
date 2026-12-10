"""Unit tests for multi-file upload behavior in upload.py.

Covers:
- accept_multiple_files=True is passed to st.file_uploader
- Single file path still works (existing behavior preserved)
- Multiple files are all processed independently
- Per-file results are shown with filenames
- Password-protected PDF in multi-file batch shows a warning (not interactive retry)
- Password-protected PDF as single file triggers the password prompt flow
- RuntimeError for one file does not abort other files
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Import real exception classes BEFORE any patching so upload.py's
# `except PasswordRequiredError:` can match them.
from frontend.services.api import PasswordRequiredError, PasswordIncorrectError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeSessionState(dict):
    """dict-backed session state supporting .get() and .pop()."""

    def pop(self, key, *args):
        return super().pop(key, *args[0] if args else None)


def _make_mock_st(session: dict | None = None):
    mock_st = MagicMock(name="st")
    ss = _FakeSessionState(session or {})
    mock_st.session_state = ss

    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)

    def _columns(spec):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [col] * n

    mock_st.columns.side_effect = _columns
    mock_st.columns.return_value = [col, col, col, col]

    expander = MagicMock()
    expander.__enter__ = MagicMock(return_value=expander)
    expander.__exit__ = MagicMock(return_value=False)
    mock_st.expander.return_value = expander

    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)
    mock_st.spinner.return_value = spinner

    mock_st.rerun = MagicMock()
    return mock_st


@contextlib.contextmanager
def _upload_view(mock_st):
    """Import upload.py under the given streamlit mock, restoring sys.modules.

    The api stub preserves the REAL PasswordRequiredError / PasswordIncorrectError
    so that `except PasswordRequiredError:` clauses inside upload.py work.

    A snapshot of every `frontend.*` entry in sys.modules is taken before
    mutation and restored exactly in a finally block, so the test leaves no
    stub or freshly imported module behind (no pollution of later tests).
    """
    saved = {k: v for k, v in sys.modules.items() if k.startswith("frontend.")}

    for dep in list(sys.modules):
        if dep.startswith("frontend."):
            del sys.modules[dep]

    api_stub = MagicMock()
    api_stub.PasswordRequiredError = PasswordRequiredError
    api_stub.PasswordIncorrectError = PasswordIncorrectError
    sys.modules["frontend.services.api"] = api_stub

    utils_stub = MagicMock()
    sys.modules["frontend.utils"] = utils_stub

    try:
        with patch.dict(sys.modules, {"streamlit": mock_st}):
            import frontend.views.upload as mod
            mod.st = mock_st
            # Ensure exception names resolve correctly in the module namespace
            mod.PasswordRequiredError = PasswordRequiredError
            mod.PasswordIncorrectError = PasswordIncorrectError
        yield mod
    finally:
        # Evict everything we (or the import) installed, then restore the
        # pre-test snapshot exactly.
        for k in list(sys.modules):
            if k.startswith("frontend."):
                del sys.modules[k]
        sys.modules.update(saved)


def _fake_file(name: str, content: bytes = b"date,merchant,amount\n2024-01-01,Shop,100\n") -> MagicMock:
    f = MagicMock()
    f.name = name
    f.getbuffer.return_value = content
    return f


def _good_result(ingested: int = 5) -> dict:
    return {"ingested": ingested, "skipped": 0, "warnings": []}


# ---------------------------------------------------------------------------
# TEST 1 — file uploader uses accept_multiple_files=True
# ---------------------------------------------------------------------------

def test_file_uploader_uses_accept_multiple_files():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = []
    mock_st.button.return_value = False

    with _upload_view(mock_st) as mod:
        mod.render(MagicMock())

    calls = mock_st.file_uploader.call_args_list
    assert any(c.kwargs.get("accept_multiple_files") is True for c in calls), (
        "st.file_uploader must be called with accept_multiple_files=True"
    )


# ---------------------------------------------------------------------------
# TEST 2 — single file is processed and shows a success banner
# ---------------------------------------------------------------------------

def test_single_file_upload_shows_success():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [_fake_file("jan.csv")]
    mock_st.button.return_value = True

    client = MagicMock()
    client.upload_statement.return_value = _good_result(5)

    with _upload_view(mock_st) as mod:
        mod.render(client)

    client.upload_statement.assert_called_once()
    mock_st.success.assert_called()


# ---------------------------------------------------------------------------
# TEST 3 — two files are both processed
# ---------------------------------------------------------------------------

def test_two_files_both_processed():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [
        _fake_file("jan.csv"),
        _fake_file("feb.csv"),
    ]
    mock_st.button.return_value = True

    client = MagicMock()
    client.upload_statement.return_value = _good_result(3)

    with _upload_view(mock_st) as mod:
        mod.render(client)

    assert client.upload_statement.call_count == 2
    names = [c.kwargs.get("filename") for c in client.upload_statement.call_args_list]
    assert "jan.csv" in names
    assert "feb.csv" in names


# ---------------------------------------------------------------------------
# TEST 4 — error for one file does not abort the other
# ---------------------------------------------------------------------------

def test_error_for_one_file_does_not_abort_others():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [
        _fake_file("jan.csv"),
        _fake_file("feb.csv"),
    ]
    mock_st.button.return_value = True

    client = MagicMock()
    client.upload_statement.side_effect = [
        RuntimeError("Server error for jan.csv"),
        _good_result(4),
    ]

    with _upload_view(mock_st) as mod:
        mod.render(client)

    assert client.upload_statement.call_count == 2
    mock_st.error.assert_called()    # error shown for first file
    mock_st.success.assert_called()  # success shown for second file


# ---------------------------------------------------------------------------
# TEST 5 — password-protected PDF in multi-file batch shows warning, not prompt
# ---------------------------------------------------------------------------

def test_password_pdf_in_multi_file_batch_shows_warning():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [
        _fake_file("jan.csv"),
        _fake_file("protected.pdf"),
    ]
    mock_st.button.return_value = True

    client = MagicMock()
    client.upload_statement.side_effect = [
        _good_result(5),
        PasswordRequiredError("protected.pdf"),
    ]

    with _upload_view(mock_st) as mod:
        mod.render(client)

    # Both files attempted
    assert client.upload_statement.call_count == 2
    # Warning shown about the protected file
    mock_st.warning.assert_called()
    # Must NOT have entered the password-prompt flow (no rerun, no pw_prompt)
    assert mock_st.session_state.get("pw_prompt") is None
    mock_st.rerun.assert_not_called()


# ---------------------------------------------------------------------------
# TEST 6 — single password-protected PDF triggers the interactive prompt
# ---------------------------------------------------------------------------

def test_single_password_pdf_triggers_prompt_flow():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [_fake_file("protected.pdf")]
    mock_st.button.return_value = True

    client = MagicMock()
    client.upload_statement.side_effect = PasswordRequiredError("protected.pdf")

    with _upload_view(mock_st) as mod:
        mod.render(client)

    assert mock_st.session_state.get("pw_prompt") is True
    assert mock_st.session_state.get("pdf_name") == "protected.pdf"
    mock_st.rerun.assert_called_once()


# ---------------------------------------------------------------------------
# TEST 7 — re-upload of same file is idempotent (skipped, not duplicated)
# ---------------------------------------------------------------------------

def test_reupload_same_file_shows_duplicate_warning():
    mock_st = _make_mock_st()
    mock_st.file_uploader.return_value = [_fake_file("jan.csv")]
    mock_st.button.return_value = True

    client = MagicMock()
    # Second upload: same file, all rows skipped
    client.upload_statement.return_value = {"ingested": 0, "skipped": 10, "warnings": []}

    with _upload_view(mock_st) as mod:
        mod.render(client)

    client.upload_statement.assert_called_once()
    mock_st.warning.assert_called()  # skipped rows → amber warning

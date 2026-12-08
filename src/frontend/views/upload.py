"""Upload page — ingest one or more CSV/PDF bank statements into FinSight AI."""
from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.services.api import APIClient, PasswordIncorrectError, PasswordRequiredError
from frontend.utils import navigate_to, page_header

_ACCEPTED_TYPES = ["csv", "pdf"]
_MAX_PASSWORD_ATTEMPTS = 5


def _clear_password_state() -> None:
    """Remove all password-prompt keys from session state."""
    for key in ("pdf_bytes", "pdf_name", "pw_prompt", "pw_attempts"):
        st.session_state.pop(key, None)


def _show_result(result: dict[str, Any], filename: str = "") -> None:
    """Render the ingest response as metric cards with optional warnings.

    Displays every field returned by the backend.  Fields not present in the
    response are silently omitted so the page remains forward-compatible if
    the backend is extended.

    The top-level status banner reflects the actual outcome:
    - Any new transactions inserted → green success.
    - No new transactions, but duplicates skipped → amber warning (duplicate
      upload with no data change).
    - Neither inserted nor skipped and no warnings → amber warning (file
      contained no parseable transactions).

    Parameters
    ----------
    result:
        Parsed ``IngestResponse`` payload from ``APIClient.upload_statement``.
    filename:
        Optional filename to include in the banner for multi-file context.
    """
    ingested: int = result.get("ingested", 0)
    skipped: int = result.get("skipped", 0)
    needs_review: int | None = result.get("needs_review_count")
    anomalies: int | None = result.get("anomalies_detected")
    warnings: list[str] = result.get("warnings", [])

    label = f"**{filename}**" if filename else "Statement"

    # ── Status banner ────────────────────────────────────────────────────────
    if ingested > 0:
        st.success(f"✅ {label} uploaded successfully.")
    elif skipped > 0:
        st.warning(
            f"⚠️ {label} — no new transactions added (all rows already exist)."
        )
    else:
        st.warning(f"⚠️ {label} — no transactions found in the file.")

    # ── Metric cards ─────────────────────────────────────────────────────────
    metrics: list[tuple[str, int]] = [
        ("Transactions Ingested", ingested),
        ("Transactions Skipped", skipped),
    ]
    if needs_review is not None:
        metrics.append(("Needs Review", needs_review))
    if anomalies is not None:
        metrics.append(("Anomalies Detected", anomalies))

    cols = st.columns(len(metrics))
    for col, (lbl, value) in zip(cols, metrics):
        col.metric(lbl, value)

    # ── Per-row warnings ──────────────────────────────────────────────────────
    if warnings:
        with st.expander(f"⚠️ Warnings ({len(warnings)})"):
            for warning in warnings:
                st.warning(warning)

    # ── Call-to-action buttons ────────────────────────────────────────────────
    if ingested > 0 or skipped > 0:
        st.divider()
        cta_cols = st.columns([1, 1, 2])
        if cta_cols[0].button(
            "📊 View Transactions",
            use_container_width=True,
            key=f"cta_txn_{filename}",
        ):
            navigate_to("Transactions")
        if cta_cols[1].button(
            "💰 Go to Dashboard",
            use_container_width=True,
            key=f"cta_dash_{filename}",
        ):
            navigate_to("Dashboard")


def _process_single_file(
    client: APIClient,
    raw_bytes: bytes,
    filename: str,
    password: str | None = None,
) -> dict[str, Any] | None:
    """Upload one file; return the result dict or None on error.

    Password-related errors are NOT caught here — they propagate so the
    caller can surface the prompt or re-try logic appropriately.
    """
    return client.upload_statement(
        file_bytes=raw_bytes,
        filename=filename,
        password=password,
    )


def render(client: APIClient) -> None:
    """Render the Upload Statement page."""
    page_header(
        "📤 Upload Statement",
        subtitle="Upload one or more bank statements for analysis",
    )

    pw_prompt_active = st.session_state.get("pw_prompt", False)

    # ------------------------------------------------------------------
    # BRANCH A: Normal upload (no active password prompt)
    # ------------------------------------------------------------------
    if not pw_prompt_active:
        uploaded_files = st.file_uploader(
            "Select statement file(s)",
            type=_ACCEPTED_TYPES,
            accept_multiple_files=True,
            help="Accepted formats: CSV, PDF. Select multiple files to upload "
                 "statements from different months at once.",
        )

        file_count = len(uploaded_files) if uploaded_files else 0

        if file_count == 1:
            st.caption(f"Selected: **{uploaded_files[0].name}**")
        elif file_count > 1:
            st.caption(
                f"Selected **{file_count} files**: "
                + ", ".join(f"**{f.name}**" for f in uploaded_files)
            )

        upload_label = (
            f"Upload {file_count} file{'s' if file_count != 1 else ''}"
            if file_count > 1
            else "Upload"
        )

        if st.button(
            upload_label,
            disabled=file_count == 0,
            use_container_width=True,
        ):
            # Process each file in order.  Password-protected PDFs in a
            # multi-file batch are flagged and reported; other files continue.
            for uf in uploaded_files:
                raw_bytes = bytes(uf.getbuffer())
                st.markdown(f"---\n**Processing: {uf.name}**")
                try:
                    with st.spinner(f"Uploading {uf.name}…"):
                        result = _process_single_file(client, raw_bytes, uf.name)
                    _show_result(result, uf.name)
                except PasswordRequiredError:
                    if file_count == 1:
                        # Single-file path: enter the interactive password flow
                        st.session_state["pdf_bytes"] = raw_bytes
                        st.session_state["pdf_name"] = uf.name
                        st.session_state["pw_prompt"] = True
                        st.session_state["pw_attempts"] = 0
                        st.rerun()
                    else:
                        # Multi-file path: flag the protected file and continue
                        st.warning(
                            f"🔒 **{uf.name}** is password-protected. "
                            "Upload it separately to provide the decryption password."
                        )
                except RuntimeError as exc:
                    st.error(f"Upload failed for **{uf.name}**: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)

    # ------------------------------------------------------------------
    # BRANCH B: Password prompt active (single-file only)
    # ------------------------------------------------------------------
    else:
        pdf_name = st.session_state.get("pdf_name", "your PDF")
        st.info(f"🔒 **{pdf_name}** is password-protected. Enter the password to continue.")

        # Keep file uploader visible but disabled
        st.file_uploader(
            "Select statement file(s)",
            type=_ACCEPTED_TYPES,
            accept_multiple_files=True,
            disabled=True,
            help="Accepted formats: CSV, PDF",
        )

        password = st.text_input("PDF Password", type="password", key="pw_input")

        if st.button("Unlock & Upload", use_container_width=True):
            if not password:
                st.warning("Password cannot be empty")
            else:
                try:
                    with st.spinner("Unlocking and uploading…"):
                        result = client.upload_statement(
                            file_bytes=st.session_state["pdf_bytes"],
                            filename=st.session_state["pdf_name"],
                            password=password,
                        )
                    _show_result(result, st.session_state["pdf_name"])
                    _clear_password_state()
                except PasswordIncorrectError:
                    st.session_state["pw_attempts"] = (
                        st.session_state.get("pw_attempts", 0) + 1
                    )
                    if st.session_state["pw_attempts"] >= _MAX_PASSWORD_ATTEMPTS:
                        st.error(
                            "Too many failed attempts. Please re-upload the file."
                        )
                        _clear_password_state()
                        st.rerun()
                    else:
                        attempts_left = (
                            _MAX_PASSWORD_ATTEMPTS - st.session_state["pw_attempts"]
                        )
                        st.error(
                            f"Incorrect password — please try again."
                            f" ({attempts_left} attempt(s) remaining)"
                        )
                except RuntimeError as exc:
                    st.error(f"Upload failed: {exc}")
                    _clear_password_state()
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)
                    _clear_password_state()

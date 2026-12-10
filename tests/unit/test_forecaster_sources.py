"""Tests for the three-condition aggregate forecast eligibility rule.

The three guards (in validation order) are:
  1. At least MIN_HISTORY_DAYS (14) distinct expense calendar days.
  2. At least MIN_HISTORY_MONTHS (2) distinct expense calendar months.
  3. At least MIN_HISTORY_SOURCES (2) distinct expense statement source files.

Income transactions (keyword-matched) are excluded from all three checks.
Duplicate re-uploads of the same filename do not inflate the source count.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
import tempfile

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from domain import Transaction
from forecasting.forecaster import (
    Forecaster,
    Forecast,
    MIN_HISTORY_DAYS,
    MIN_HISTORY_MONTHS,
    MIN_HISTORY_SOURCES,
    next_calendar_month_range,
)
from ingestion.transaction_store import TransactionStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _store(tmp_path, txns: list[Transaction]) -> TransactionStore:
    s = TransactionStore(str(tmp_path / "test.db"))
    s.insert(txns)
    return s


def _expense_days(n: int, start: date, source: str) -> list[Transaction]:
    return [
        Transaction(
            date=start + timedelta(days=i),
            merchant="Swiggy",
            amount=600.0,
            category="Dining",
            source_file=source,
        )
        for i in range(n)
    ]


def _two_month_two_source_store(tmp_path) -> TransactionStore:
    """Baseline: passes all three guards.

    file_a: Jan 20–Feb 4 (16 days, 2 months)
    file_b: Feb 5–Feb 20  (16 more days, same months)
    Total: 32 distinct expense days, 2 months (Jan+Feb), 2 sources.
    """
    txns = (
        _expense_days(16, date(2026, 1, 20), "january.csv")
        + _expense_days(16, date(2026, 2, 5), "february.csv")
    )
    return _store(tmp_path, txns)


# ---------------------------------------------------------------------------
# 1. MIN_HISTORY_SOURCES constant
# ---------------------------------------------------------------------------

def test_min_history_sources_is_two():
    assert MIN_HISTORY_SOURCES == 2


# ---------------------------------------------------------------------------
# 2. One source file — rejected even with 2 months and 14+ days
# ---------------------------------------------------------------------------

class TestOneSourceRejected:

    def test_one_file_two_months_rejected(self, tmp_path):
        """A single file spanning 2 months satisfies months+days but not sources."""
        txns = _expense_days(20, date(2026, 1, 20), "single.csv")
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        err = str(exc_info.value)
        assert "statement file" in err.lower(), f"Expected source-file error, got: {err!r}"

    def test_one_file_100_transactions_rejected(self, tmp_path):
        """Transaction count is irrelevant; source count is what matters.
        Use 2 months of data so the month guard passes and the source guard fires."""
        txns = [
            Transaction(
                date=date(2026, 1, 20) + timedelta(days=i % 40),
                merchant="FreshMart",
                amount=1000.0,
                category="Groceries",
                source_file="big_statement.csv",
            )
            for i in range(100)
        ]
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate(30, store)
        assert "statement file" in str(exc_info.value).lower()

    def test_error_message_contains_source_count(self, tmp_path):
        txns = _expense_days(20, date(2026, 1, 20), "one.csv")
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        assert "1" in str(exc_info.value)
        assert str(MIN_HISTORY_SOURCES) in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. Two sources — success cases
# ---------------------------------------------------------------------------

class TestTwoSourcesPass:

    def test_two_files_two_months_passes(self, tmp_path):
        store = _two_month_two_source_store(tmp_path)
        f = Forecaster()
        result = f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        assert isinstance(result, Forecast)
        assert len(result.points) > 0

    def test_forecast_aggregate_rolling_also_requires_two_sources(self, tmp_path):
        """The rolling aggregate endpoint also enforces the source check."""
        txns = _expense_days(20, date(2026, 1, 20), "single.csv")
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate(30, store)
        assert "statement file" in str(exc_info.value).lower()

    def test_two_files_next_month_endpoint(self, tmp_path):
        """forecast_aggregate_next_month passes with two distinct source files."""
        store = _two_month_two_source_store(tmp_path)
        f = Forecaster()
        result = f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        assert result.category == "Total Expenses"


# ---------------------------------------------------------------------------
# 4. Guard ordering: days → months → sources
# ---------------------------------------------------------------------------

class TestGuardOrdering:

    def test_day_guard_fires_before_month_guard(self, tmp_path):
        """3 expense days across 2 months and 2 files → day guard fires first."""
        txns = [
            Transaction(date=date(2026, 1, 31), merchant="Swiggy",
                        amount=500.0, category="Dining", source_file="a.csv"),
            Transaction(date=date(2026, 2, 1), merchant="Swiggy",
                        amount=500.0, category="Dining", source_file="b.csv"),
            Transaction(date=date(2026, 2, 2), merchant="Swiggy",
                        amount=500.0, category="Dining", source_file="b.csv"),
        ]
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        err = str(exc_info.value)
        assert str(MIN_HISTORY_DAYS) in err
        assert "month" not in err.lower()
        assert "statement file" not in err.lower()

    def test_month_guard_fires_before_source_guard(self, tmp_path):
        """14+ days from 2 sources but only 1 month → month guard fires before source."""
        txns = (
            _expense_days(10, date(2026, 1, 1), "a.csv")
            + _expense_days(10, date(2026, 1, 12), "b.csv")
        )
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 2, 1))
        err = str(exc_info.value)
        assert "month" in err.lower()
        assert "statement file" not in err.lower()

    def test_source_guard_fires_last(self, tmp_path):
        """2 months + 14 days + 1 source → only the source guard fires."""
        txns = _expense_days(20, date(2026, 1, 20), "only_one.csv")
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        err = str(exc_info.value)
        assert "statement file" in err.lower()
        assert "month" not in err.lower()
        assert str(MIN_HISTORY_DAYS) not in err


# ---------------------------------------------------------------------------
# 5. Income exclusion
# ---------------------------------------------------------------------------

class TestIncomeExclusion:

    def test_income_source_does_not_count_toward_two_sources(self, tmp_path):
        """Salary Credit in a second file must not satisfy the 2-source rule."""
        expense_txns = _expense_days(20, date(2026, 1, 20), "expenses.csv")
        income_txns = [
            Transaction(date=date(2026, 2, i + 1), merchant="Salary Credit",
                        amount=65000.0, category="Other", source_file="salary.csv")
            for i in range(5)
        ]
        store = _store(tmp_path, expense_txns + income_txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        err = str(exc_info.value)
        assert "statement file" in err.lower(), (
            f"Income-only second source must not satisfy source requirement: {err!r}"
        )

    def test_income_transactions_excluded_from_day_count(self, tmp_path):
        """Income days must not count toward the 14-day requirement."""
        # 10 expense days (< 14) + 10 income days from a second source
        expense_txns = _expense_days(10, date(2026, 1, 1), "expenses.csv")
        income_txns = [
            Transaction(date=date(2026, 2, i + 1), merchant="Salary Credit",
                        amount=65000.0, category="Other", source_file="salary.csv")
            for i in range(10)
        ]
        store = _store(tmp_path, expense_txns + income_txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        err = str(exc_info.value)
        # Should fail on 14-day guard (only 10 expense days)
        assert str(MIN_HISTORY_DAYS) in err


# ---------------------------------------------------------------------------
# 6. Duplicate re-upload does not inflate source count
# ---------------------------------------------------------------------------

class TestDuplicateUploadDoesNotInflateSources:

    def test_same_filename_twice_counts_as_one_source(self, tmp_path):
        """Re-uploading a statement keeps the same source_file value → still 1 source."""
        txns = _expense_days(20, date(2026, 1, 20), "statement.csv")
        # The unique index prevents duplicate rows; source count stays 1
        store = _store(tmp_path, txns)
        # Try inserting the same rows again — skipped by unique index
        inserted, skipped = store.insert(txns)
        assert inserted == 0
        assert skipped == len(txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        assert "statement file" in str(exc_info.value).lower()

    def test_same_file_different_name_counts_as_two_sources(self, tmp_path):
        """Technically distinct filenames → counts as 2 sources even if same content."""
        from datetime import timedelta
        # Simulate uploading the same transactions with two filenames
        txns_a = _expense_days(10, date(2026, 1, 20), "jan_v1.csv")
        txns_b = _expense_days(10, date(2026, 2, 5), "jan_v2.csv")
        store = _store(tmp_path, txns_a + txns_b)
        f = Forecaster()
        # 2 sources, 2 months, 20 days → all guards pass
        result = f.forecast_aggregate_next_month(store, today=date(2026, 3, 1))
        assert isinstance(result, Forecast)


# ---------------------------------------------------------------------------
# 7. Two files covering same month → month guard still applies
# ---------------------------------------------------------------------------

class TestTwoFilesOneSameMonth:

    def test_two_files_same_month_rejected_by_month_guard(self, tmp_path):
        """Two different files but only one expense month → month guard fires."""
        txns = (
            _expense_days(10, date(2026, 1, 1), "jan_first.csv")
            + _expense_days(10, date(2026, 1, 15), "jan_second.csv")
        )
        store = _store(tmp_path, txns)
        f = Forecaster()
        with pytest.raises(ValueError) as exc_info:
            f.forecast_aggregate_next_month(store, today=date(2026, 2, 1))
        err = str(exc_info.value)
        assert "month" in err.lower()
        assert "statement file" not in err.lower()


# ---------------------------------------------------------------------------
# 8. Existing category forecast unaffected
# ---------------------------------------------------------------------------

class TestCategoryForecastUnchanged:

    def test_category_forecast_no_source_check(self, tmp_path):
        """forecast_category does NOT check source count."""
        from ingestion.synthetic_generator import SyntheticGenerator
        gen = SyntheticGenerator()
        txns = gen.generate(n=500, seed=42)
        for t in txns:
            t.source_file = "synthetic"  # single source
        store = _store(tmp_path, txns)
        f = Forecaster()
        result = f.forecast_category("Groceries", 7, store)
        assert isinstance(result, Forecast)
        assert len(result.points) == 7

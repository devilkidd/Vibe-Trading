"""Tests for the baostock A-share OHLCV loader.

No network is used: a stub ``baostock`` module is installed into ``sys.modules``
so login/query/logout run against fakes. Real-data smoke would live in a
``tests/_smoke_baostock_real.py`` if/when needed.
"""

from __future__ import annotations

import builtins
from types import SimpleNamespace

import pandas as pd
import pytest

from backtest.loaders.baostock import DataLoader, _is_a_share, _to_baostock_code


# ---------------------------------------------------------------------------
# Symbol detection / translation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code, expected",
    [
        ("000001.SZ", True),
        ("600519.SH", True),
        ("835174.BJ", True),
        ("000001", True),
        ("600519", True),
        ("AAPL.US", False),
        ("00700.HK", False),
        ("BTC-USDT", False),
        ("12345", False),  # 5-digit
        ("000001A", False),  # contains letter
    ],
)
def test_is_a_share(code: str, expected: bool) -> None:
    assert _is_a_share(code) is expected


@pytest.mark.parametrize(
    "code, expected",
    [
        ("600519.SH", "sh.600519"),
        ("000001.SZ", "sz.000001"),
        ("835174.BJ", "bj.835174"),
        ("600519", "sh.600519"),  # 6 -> sh
        ("000001", "sz.000001"),  # 0 -> sz
        ("300750", "sz.300750"),  # 3 -> sz
        ("688981", "sh.688981"),  # 6 -> sh (科创板)
        ("832000", "bj.832000"),  # 8 -> bj
        ("159915", "sz.159915"),  # 1 -> sz (ETF)
        ("518880", "sh.518880"),  # 5 -> sh (ETF)
    ],
)
def test_to_baostock_code(code: str, expected: str) -> None:
    assert _to_baostock_code(code) == expected


# ---------------------------------------------------------------------------
# Fake baostock module (no network, no HTTP)
# ---------------------------------------------------------------------------


class _FakeResult:
    """Forward-only cursor mimicking baostock's ResultData."""

    def __init__(self, rows: list[list[str]], fields: list[str], error_code: str = "0"):
        self._rows = rows
        self.fields = fields
        self.error_code = error_code
        self.error_msg = "success"
        self._idx = -1

    def next(self) -> bool:
        self._idx += 1
        return self._idx < len(self._rows)

    def get_row_data(self) -> list[str]:
        return self._rows[self._idx]


class _FakeLoginResult:
    def __init__(self, error_code: str = "0", error_msg: str = "success"):
        self.error_code = error_code
        self.error_msg = error_msg


def _fake_k_rows() -> list[list[str]]:
    return [
        ["2025-01-02", "11.73", "11.77", "11.40", "11.43", "1000000"],
        ["2025-01-03", "11.44", "11.54", "11.32", "11.38", "800000"],
        ["2025-01-06", "11.38", "11.48", "11.31", "11.44", "950000"],
    ]


@pytest.fixture
def fake_baostock(monkeypatch: pytest.MonkeyPatch) -> "_FakeBaoStock":
    """Install a stub ``baostock`` module capturing login/query/logout calls."""
    fake = _FakeBaoStock()
    monkeypatch.setitem(__import__("sys").modules, "baostock", fake)
    return fake


class _FakeBaoStock:
    """Drop-in for the ``baostock`` module capturing every call (no network)."""

    def __init__(self) -> None:
        self.calls: dict[str, list] = {"login": [], "logout": [], "query": []}

    def login(self) -> _FakeLoginResult:
        self.calls["login"].append(True)
        return _FakeLoginResult()

    def logout(self) -> _FakeLoginResult:
        self.calls["logout"].append(True)
        return _FakeLoginResult()

    def query_history_k_data_plus(self, code, fields, **kwargs) -> _FakeResult:
        self.calls["query"].append((code, fields, kwargs))
        return _FakeResult(_fake_k_rows(), ["date", "open", "high", "low", "close", "volume"])


# ---------------------------------------------------------------------------
# Loader behavior
# ---------------------------------------------------------------------------


def test_fetch_daily_translates_symbol_and_normalizes(
    fake_baostock: SimpleNamespace,
) -> None:
    loader = DataLoader()
    out = loader.fetch(["000001.SZ"], "2025-01-01", "2025-01-10", interval="1D")

    assert "000001.SZ" in out
    df = out["000001.SZ"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "trade_date"
    assert len(df) == 3
    # Numeric coercion from string-typed BaoStock frame.
    assert df["close"].dtype.kind in "fi"
    # Symbol translated to baostock form.
    assert fake_baostock.calls["query"][0][0] == "sz.000001"


def test_fetch_bare_ticker_inferred_to_sh(fake_baostock: SimpleNamespace) -> None:
    loader = DataLoader()
    loader.fetch(["600519"], "2025-01-01", "2025-01-10")
    assert fake_baostock.calls["query"][0][0] == "sh.600519"


def test_fetch_passes_frequency_and_adjustflag(fake_baostock: SimpleNamespace) -> None:
    loader = DataLoader()
    loader.fetch(["600519.SH"], "2025-01-01", "2025-01-10", interval="5m")
    _, _, kwargs = fake_baostock.calls["query"][0]
    assert kwargs["frequency"] == "5"
    assert kwargs["adjustflag"] == "2"  # 前复权 qfq


def test_fetch_skips_non_a_share_symbols(fake_baostock: SimpleNamespace) -> None:
    loader = DataLoader()
    out = loader.fetch(["AAPL.US", "00700.HK", "BTC-USDT"], "2025-01-01", "2025-01-10")
    assert out == {}
    # No login when nothing to fetch (a_share_codes is empty -> early return).
    assert fake_baostock.calls["login"] == []


def test_fetch_rejects_unknown_interval(fake_baostock: SimpleNamespace) -> None:
    loader = DataLoader()
    with pytest.raises(ValueError, match="Unsupported interval"):
        loader.fetch(["000001.SZ"], "2025-01-01", "2025-01-10", interval="3D")


def test_fetch_always_logs_out_even_on_error(
    fake_baostock: SimpleNamespace,
) -> None:
    """logout must run in finally even when a query raises."""
    def boom(code, fields, **kwargs):
        raise RuntimeError("network down")

    fake_baostock.query_history_k_data_plus = boom
    loader = DataLoader()
    loader.fetch(["000001.SZ"], "2025-01-01", "2025-01-10")
    assert fake_baostock.calls["login"] == [True]
    assert fake_baostock.calls["logout"] == [True]


def test_fetch_returns_empty_when_query_reports_error(
    fake_baostock: SimpleNamespace,
) -> None:
    fake_baostock.query_history_k_data_plus = lambda *a, **k: _FakeResult(
        [], ["date", "open", "high", "low", "close", "volume"], error_code="9001",
    )
    loader = DataLoader()
    out = loader.fetch(["000001.SZ"], "2025-01-01", "2025-01-10")
    assert out == {}


def test_fetch_returns_empty_when_no_rows(
    fake_baostock: SimpleNamespace,
) -> None:
    fake_baostock.query_history_k_data_plus = lambda *a, **k: _FakeResult(
        [], ["date", "open", "high", "low", "close", "volume"],
    )
    loader = DataLoader()
    out = loader.fetch(["000001.SZ"], "2030-01-01", "2030-01-02")
    assert out == {}


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def test_is_available_false_when_baostock_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def blocking_import(name, *args, **kwargs):
        if name == "baostock" or name.startswith("baostock."):
            raise ImportError("baostock not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)
    assert DataLoader().is_available() is False


def test_is_available_true_when_baostock_present(
    fake_baostock: SimpleNamespace,
) -> None:
    assert DataLoader().is_available() is True


def test_fetch_skips_when_package_missing(
    monkeypatch: pytest.MonkeyPatch, fake_baostock: _FakeBaoStock,
) -> None:
    """If the package is gone at fetch time, return {} instead of crashing."""
    loader = DataLoader()
    monkeypatch.setattr(loader, "is_available", lambda: False)
    out = loader.fetch(["000001.SZ"], "2025-01-01", "2025-01-10")
    assert out == {}
    assert fake_baostock.calls["login"] == []


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------


def test_registry_lists_baostock_in_a_share_chain() -> None:
    from backtest.loaders.registry import (
        FALLBACK_CHAINS,
        LOADER_REGISTRY,
        VALID_SOURCES,
        _ensure_registered,
    )

    _ensure_registered()
    assert "baostock" in LOADER_REGISTRY
    assert "baostock" in VALID_SOURCES
    chain = FALLBACK_CHAINS["a_share"]
    assert "baostock" in chain
    # Order: tushare (auth) > mootdx (TCP) > baostock (HTTP free) > akshare.
    assert chain.index("mootdx") < chain.index("baostock")
    assert chain.index("baostock") < chain.index("akshare")
    assert chain.index("tushare") < chain.index("mootdx")

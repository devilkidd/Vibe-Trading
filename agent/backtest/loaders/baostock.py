"""BaoStock loader: free, no-auth A-share OHLCV via the baostock.com HTTP API.

BaoStock (http://baostock.com) is a free, no-token securities data service for
Chinese A-shares (SH/SZ/BJ). It serves daily / weekly / monthly plus 5 / 15 / 30
/ 60-minute bars. A ``login``/``logout`` handshake is required around every query
batch; the loader opens one session per ``fetch()`` call and always logs out in a
``finally`` block.

Scope: A-share OHLCV only. Symbol format is auto-detected from a 6-digit ticker
or a ``.SH/.SZ/.BJ`` suffix and translated to BaoStock's ``sh.600000`` form.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

from backtest.loaders.base import cached_loader_fetch, validate_date_range
from backtest.loaders.registry import register

logger = logging.getLogger(__name__)

# BaoStock frequency codes (see baostock docs).
_DAILY_FREQ: dict[str, str] = {
    "1D": "d",
    "1W": "w",
    "1M": "m",
}
_INTRADAY_FREQ: dict[str, str] = {
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1H": "60",
}
_FREQ_MAP = {**_DAILY_FREQ, **_INTRADAY_FREQ}

# 前复权 (qfq) to match the akshare loader's adjust="qfq" convention.
_ADJUST_FLAG = "2"
# Only OHLCV columns are needed by the loader contract.
_FIELDS = "date,open,high,low,close,volume"


def _is_a_share(code: str) -> bool:
    """Accept ``.SH/.SZ/.BJ`` suffix or a bare 6-digit A-share ticker."""
    upper = code.upper()
    if upper.endswith((".SH", ".SZ", ".BJ")):
        return True
    return len(code) == 6 and code.isdigit()


def _to_baostock_code(code: str) -> str:
    """Translate a project symbol into BaoStock's ``sh.600000`` form.

    Exchange routing by 6-digit prefix:
      6 / 5 / 9 -> sh (主板/科创板, ETF/基金, B股)
      0 / 1 / 3 -> sz (主板/创业板, ETF)
      4 / 8     -> bj (北交所)
    """
    digits, _, suffix = code.upper().partition(".")
    if suffix:
        return f"{suffix.lower()}.{digits}"
    # Infer the exchange from the leading digit when no suffix is given.
    if digits[0] in ("6", "5", "9"):
        market = "sh"
    elif digits[0] in ("0", "1", "3"):
        market = "sz"
    elif digits[0] in ("4", "8"):
        market = "bj"
    else:
        market = "sh"
    return f"{market}.{digits}"


@register
class DataLoader:
    """BaoStock-backed A-share OHLCV loader (free, no auth)."""

    name = "baostock"
    markets = {"a_share"}
    requires_auth = False

    def is_available(self) -> bool:
        """Available if the ``baostock`` package is importable."""
        try:
            import baostock  # noqa: F401
            return True
        except ImportError:
            return False

    def fetch(
        self,
        codes: List[str],
        start_date: str,
        end_date: str,
        *,
        interval: str = "1D",
        fields: Optional[List[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch A-share OHLCV via BaoStock.

        Args:
            codes: Symbol list. ``.SH/.SZ/.BJ`` suffix or bare 6-digit
                tickers; non-A-share symbols are silently skipped.
            start_date: YYYY-MM-DD.
            end_date: YYYY-MM-DD.
            interval: One of ``1D / 1W / 1M / 5m / 15m / 30m / 1H``.
            fields: Ignored.

        Returns:
            Mapping symbol -> OHLCV DataFrame.

        Raises:
            ValueError: If ``interval`` is not in the supported set.
        """
        validate_date_range(start_date, end_date)
        if interval not in _FREQ_MAP:
            raise ValueError(
                f"Unsupported interval for baostock: {interval!r}. "
                f"Supported: {sorted(_FREQ_MAP)}"
            )

        a_share_codes = [c for c in codes if _is_a_share(c)]
        if not a_share_codes:
            return {}

        if not self.is_available():
            logger.warning(
                "baostock: package not installed; skipping %d code(s)",
                len(a_share_codes),
            )
            return {}

        result: Dict[str, pd.DataFrame] = {}
        import baostock as bs

        lg = bs.login()
        if getattr(lg, "error_code", "0") != "0":
            logger.warning(
                "baostock login failed: %s", getattr(lg, "error_msg", "unknown")
            )
            return result
        try:
            for code in a_share_codes:
                try:
                    df = cached_loader_fetch(
                        source=self.name,
                        symbol=code,
                        timeframe=interval,
                        start_date=start_date,
                        end_date=end_date,
                        fields=None,
                        fetch=lambda code=code: self._fetch_one(
                            bs, code, start_date, end_date, interval
                        ),
                    )
                    if df is not None and not df.empty:
                        result[code] = df
                except Exception as exc:
                    logger.warning("baostock failed for %s: %s", code, exc)
        finally:
            bs.logout()
        return result

    def _fetch_one(
        self, bs, code: str, start_date: str, end_date: str, interval: str,
    ) -> Optional[pd.DataFrame]:
        bs_code = _to_baostock_code(code)
        rs = bs.query_history_k_data_plus(
            bs_code,
            _FIELDS,
            start_date=start_date,
            end_date=end_date,
            frequency=_FREQ_MAP[interval],
            adjustflag=_ADJUST_FLAG,
        )
        if getattr(rs, "error_code", "0") != "0":
            logger.warning(
                "baostock query failed for %s: %s",
                code, getattr(rs, "error_msg", "unknown"),
            )
            return None
        # ResultData is a forward-only cursor; drain it into a DataFrame.
        rows: list[list[str]] = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return None
        return self._normalize(pd.DataFrame(rows, columns=rs.fields))

    @staticmethod
    def _normalize(df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Normalize BaoStock's string-typed frame to the OHLCV contract.

        BaoStock returns every field as a string, so each column is coerced to
        numeric with ``errors="coerce"``; rows missing OHLC are dropped.
        """
        if df is None or df.empty:
            return None
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        out = out.set_index("date").sort_index()
        out.index.name = "trade_date"
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out[["open", "high", "low", "close", "volume"]].dropna(
            subset=["open", "high", "low", "close"]
        )
        return out if not out.empty else None

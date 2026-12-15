"""Authoritative macro rates/inflation (FRED) and market close (Yahoo Finance) context fetcher."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from news_brief.models import MacroMarketIndicator

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_JSON_URL = "https://api.stlouisfed.org/fred/series/observations"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


@dataclass(frozen=True)
class _FREDSeriesSpec:
    series_id: str
    label: str
    kind: str  # "rate" or "yoy_index"


@dataclass(frozen=True)
class _YahooSymbolSpec:
    symbol: str
    label: str
    is_currency: bool = False


_FRED_SERIES: tuple[_FREDSeriesSpec, ...] = (
    _FREDSeriesSpec("DFF", "Fed Funds", "rate"),
    _FREDSeriesSpec("DGS10", "10Y Treasury", "rate"),
    _FREDSeriesSpec("DGS2", "2Y Treasury", "rate"),
    _FREDSeriesSpec("CPIAUCSL", "US CPI (YoY)", "yoy_index"),
    _FREDSeriesSpec("PCEPILFE", "Core PCE (YoY)", "yoy_index"),
)

_YAHOO_SYMBOLS: tuple[_YahooSymbolSpec, ...] = (
    _YahooSymbolSpec("^GSPC", "S&P 500", is_currency=False),
    _YahooSymbolSpec("^IXIC", "Nasdaq", is_currency=False),
    _YahooSymbolSpec("^SOX", "PHLX Semi (SOX)", is_currency=False),
    _YahooSymbolSpec("NVDA", "NVIDIA", is_currency=True),
    _YahooSymbolSpec("TSM", "TSMC", is_currency=True),
)


def _parse_fred_csv(csv_text: str) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for idx, line in enumerate(csv_text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if idx == 0 and stripped.lower().startswith(("observation_date", "date")):
            continue
        parts = stripped.split(",", 1)
        if len(parts) != 2:
            continue
        obs_date, raw_val = parts[0].strip(), parts[1].strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        try:
            rows.append((obs_date, float(raw_val)))
        except ValueError:
            continue
    return rows


def _parse_fred_json(payload: dict) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for item in payload.get("observations") or []:
        if not isinstance(item, dict):
            continue
        obs_date = (item.get("date") or "").strip()
        raw_val = (item.get("value") or "").strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        try:
            rows.append((obs_date, float(raw_val)))
        except ValueError:
            continue
    return rows


def _build_fred_indicator(spec: _FREDSeriesSpec, rows: list[tuple[str, float]]) -> MacroMarketIndicator | None:
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: r[0])
    latest_date, latest_val = rows[-1]

    if spec.kind == "rate":
        change = ""
        if len(rows) >= 2:
            diff_bps = round((latest_val - rows[-2][1]) * 100)
            change = f"{diff_bps:+d} bps" if diff_bps != 0 else "unch"
        return MacroMarketIndicator(
            label=spec.label,
            category="macro",
            value=f"{latest_val:.2f}%",
            change=change,
            as_of=latest_date,
            source="FRED",
        )

    # Monthly index -> compute YoY % vs 12 months earlier, and MoM % change
    by_date = dict(rows)
    prior_year_val: float | None = None
    try:
        target_year = int(latest_date[:4]) - 1
        target_date = f"{target_year}{latest_date[4:]}"
        prior_year_val = by_date.get(target_date)
    except ValueError:
        prior_year_val = None
    if prior_year_val is None and len(rows) >= 13:
        prior_year_val = rows[-13][1]
    if prior_year_val is None or prior_year_val == 0:
        return None

    yoy = ((latest_val - prior_year_val) / prior_year_val) * 100.0
    change = ""
    if len(rows) >= 2 and rows[-2][1] != 0:
        mom = ((latest_val - rows[-2][1]) / rows[-2][1]) * 100.0
        change = f"{mom:+.2f}% MoM"

    return MacroMarketIndicator(
        label=spec.label,
        category="macro",
        value=f"{yoy:.1f}%",
        change=change,
        as_of=latest_date,
        source="FRED",
    )


def _build_yahoo_indicator(spec: _YahooSymbolSpec, payload: dict) -> MacroMarketIndicator | None:
    results = ((payload.get("chart") or {}).get("result")) or []
    if not results or not isinstance(results[0], dict):
        return None
    result = results[0]
    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    quote_blocks = ((result.get("indicators") or {}).get("quote")) or []
    closes = (quote_blocks[0].get("close") or []) if quote_blocks and isinstance(quote_blocks[0], dict) else []

    valid: list[tuple[str, float]] = []
    for ts, close in zip(timestamps, closes):
        if close is None:
            continue
        try:
            date_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            valid.append((date_str, float(close)))
        except (TypeError, ValueError, OSError):
            continue

    latest_close: float | None = None
    prev_close: float | None = None
    as_of = ""

    if len(valid) >= 2:
        as_of, latest_close = valid[-1]
        prev_close = valid[-2][1]
    elif len(valid) == 1:
        as_of, latest_close = valid[0]
        raw_prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        prev_close = float(raw_prev) if raw_prev is not None else None
    else:
        raw_price = meta.get("regularMarketPrice")
        raw_prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        if raw_price is not None:
            latest_close = float(raw_price)
            prev_close = float(raw_prev) if raw_prev is not None else None
            raw_time = meta.get("regularMarketTime")
            if raw_time:
                as_of = datetime.fromtimestamp(int(raw_time), tz=timezone.utc).strftime("%Y-%m-%d")
            else:
                as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if latest_close is None:
        return None

    change = ""
    if prev_close is not None and prev_close != 0:
        pct = ((latest_close - prev_close) / prev_close) * 100.0
        change = f"{pct:+.2f}%"

    value = f"${latest_close:,.2f}" if spec.is_currency else f"{latest_close:,.2f}"
    return MacroMarketIndicator(
        label=spec.label,
        category="market",
        value=value,
        change=change,
        as_of=as_of,
        source="Yahoo Finance",
    )


class MacroMarketFetcher:
    """Fetches zero-key FRED macro series and Yahoo Finance market closes with graceful fallback."""

    def __init__(
        self,
        *,
        fred_api_key: str | None = None,
        timeout_seconds: float = 18.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.fred_api_key = (fred_api_key or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _get(self, client: httpx.Client, url: str, params: dict[str, str]) -> httpx.Response:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; DailyStrategicBriefAgent/0.2; +https://github.com/akhagrawal/daily-news-brief-agent)"
        }
        return client.get(url, params=params, headers=headers, timeout=self.timeout_seconds)

    def _fetch_fred(self, client: httpx.Client, spec: _FREDSeriesSpec, cosd: str) -> MacroMarketIndicator | None:
        if self.fred_api_key:
            resp = self._get(
                client,
                FRED_JSON_URL,
                {
                    "series_id": spec.series_id,
                    "api_key": self.fred_api_key,
                    "file_type": "json",
                    "observation_start": cosd,
                },
            )
            resp.raise_for_status()
            rows = _parse_fred_json(resp.json())
        else:
            resp = self._get(
                client,
                FRED_CSV_URL,
                {"id": spec.series_id, "cosd": cosd},
            )
            resp.raise_for_status()
            rows = _parse_fred_csv(resp.text)
        return _build_fred_indicator(spec, rows)

    def _fetch_yahoo(self, client: httpx.Client, spec: _YahooSymbolSpec) -> MacroMarketIndicator | None:
        resp = self._get(
            client,
            YAHOO_CHART_URL.format(symbol=spec.symbol),
            {"range": "5d", "interval": "1d"},
        )
        resp.raise_for_status()
        return _build_yahoo_indicator(spec, resp.json())

    def fetch(self) -> list[MacroMarketIndicator]:
        cosd = (datetime.now(timezone.utc) - timedelta(days=550)).strftime("%Y-%m-%d")
        indicators: list[MacroMarketIndicator] = []

        if self._client is not None:
            client = self._client
            should_close = False
        else:
            client = httpx.Client(timeout=self.timeout_seconds, follow_redirects=True)
            should_close = True

        try:
            for spec in _FRED_SERIES:
                try:
                    item = self._fetch_fred(client, spec, cosd)
                    if item is not None:
                        indicators.append(item)
                except Exception as exc:
                    logger.debug("FRED fetch failed for %s: %s", spec.series_id, exc)

            for spec in _YAHOO_SYMBOLS:
                try:
                    item = self._fetch_yahoo(client, spec)
                    if item is not None:
                        indicators.append(item)
                except Exception as exc:
                    logger.debug("Yahoo Finance fetch failed for %s: %s", spec.symbol, exc)
        finally:
            if should_close:
                client.close()

        return indicators

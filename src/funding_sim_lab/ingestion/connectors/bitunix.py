"""Bitunix USDT-margined perpetual connector — reference implementation.

Subclass of :class:`HttpConnectorTemplate`. Uses the public
``/api/v1/futures/market`` endpoints (no authentication required):

* ``GET /api/v1/futures/market/trading_pairs`` — instrument metadata
* ``GET /api/v1/futures/market/get_funding_rate_history?symbol=...`` —
  funding-rate history. Payload rows include ``markPrice`` so every row
  gets a real mark price (unlike Binance / OKX / Bybit where only ticker
  time has one).
* ``GET /api/v1/futures/market/tickers`` — 24h volume (``quoteVol``).
* ``GET /api/v1/futures/market/funding_rate?symbol=...`` — current
  funding info per symbol, used to learn the per-symbol
  ``fundingInterval`` (Bitunix allows variable intervals) and
  ``nextFundingTime``.

Notable differences vs the other three reference connectors:

* The Bitunix futures API is exclusively perpetual, so there is no
  ``contractType`` field to filter on. We filter on ``quote`` instead.
* ``symbol`` is already the canonical form ``BTCUSDT``.
* Response wrapper is ``{"code": 0, "data": ..., "msg": "Success"}``.
* Funding interval is *variable per symbol*. We call the current
  ``funding_rate`` endpoint once per symbol to discover each interval
  and back-fill ``funding_interval_hours`` on every history row, plus
  attach ``nextFundingTime`` to the latest row.

HTTP I/O goes through ``_http_get`` so tests monkeypatch it and no real
network is touched.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from funding_sim_lab.ingestion.connectors.template import HttpConnectorTemplate
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent, RawOrderbookSnapshot, RawOrderbookSnapshot


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BitunixReferenceConnector(HttpConnectorTemplate):
    exchange_name = "bitunix"
    base_url = "https://fapi.bitunix.com"
    default_funding_interval_hours = 8

    def _http_get(self, path: str, params: dict | None = None) -> Any:
        import json as _json
        import urllib.parse
        import urllib.request

        url = self.base_url + path
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "funding-sim-lab/0"})
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            return _json.loads(resp.read().decode("utf-8"))

    # ---- endpoint config ---------------------------------------------------

    def _instruments_endpoint(self) -> tuple[str, dict | None]:
        return "/api/v1/futures/market/trading_pairs", None

    def _funding_history_endpoint(
        self, symbol: str, limit: int, end_time: datetime | None
    ) -> tuple[str, dict | None]:
        params: dict[str, Any] = {
            "symbol": symbol.upper(),
            "limit": min(max(limit, 1), 200),
        }
        if end_time is not None:
            params["endTime"] = int(end_time.timestamp() * 1000)
        return "/api/v1/futures/market/get_funding_rate_history", params

    def _tickers_endpoint(self) -> tuple[str, dict | None]:
        return "/api/v1/futures/market/tickers", None

    def _funding_rate_endpoint(self, symbol: str) -> tuple[str, dict | None]:
        return "/api/v1/futures/market/funding_rate", {"symbol": symbol.upper()}

    # ---- parsers -----------------------------------------------------------

    def _to_instruments(self, raw: Any) -> list[InstrumentInfo]:
        if not isinstance(raw, dict):
            return []
        data = raw.get("data", []) or []
        out: list[InstrumentInfo] = []
        for s in data:
            symbol = s.get("symbol")
            if not symbol:
                continue
            quote = s.get("quote") or "USDT"
            if quote not in ("USDT", "USDC"):
                continue
            status = (s.get("symbolStatus") or "").upper()
            is_active = status == "OPEN" or status == ""
            out.append(
                InstrumentInfo(
                    exchange=self.exchange_name,
                    venue_symbol=symbol,
                    canonical_symbol=symbol,  # already canonical
                    contract_type="perpetual",
                    base_asset=s.get("base"),
                    quote_asset=quote,
                    settle_asset=quote,  # linear perpetuals settle in quote
                    funding_interval_hours=self.default_funding_interval_hours,
                    is_active=is_active,
                )
            )
        return out

    def _to_raw_events(self, raw: Any, symbol: str) -> list[RawFundingEvent]:
        if not isinstance(raw, dict):
            return []
        data = raw.get("data", []) or []
        out: list[RawFundingEvent] = []
        sym_upper = symbol.upper()
        for r in data:
            try:
                ts_ms = int(r["fundingTime"])
                rate = float(r["fundingRate"])
            except (KeyError, TypeError, ValueError):
                continue
            ts_iso = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
            mark = _to_float(r.get("markPrice"))
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=sym_upper,
                    ts=ts_iso,
                    funding_rate=rate,
                    mark_price=mark,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload=dict(r),
                )
            )
        return out

    # ---- enrichment: tickers + current funding_rate ------------------------

    def _fetch_ticker_map(self) -> dict[str, dict]:
        path, params = self._tickers_endpoint()
        try:
            raw = self._http_get(path, params)
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        rows = raw.get("data", []) or []
        return {row.get("symbol"): row for row in rows if row.get("symbol")}

    def _fetch_current_funding(self, symbol: str) -> dict | None:
        path, params = self._funding_rate_endpoint(symbol)
        try:
            raw = self._http_get(path, params)
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        data = raw.get("data")
        # API returns either a list or a single object depending on version.
        if isinstance(data, list):
            return data[0] if data else None
        if isinstance(data, dict):
            return data
        return None

    def fetch_funding_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        events = super().fetch_funding_history(symbols, limit=limit, end_time=end_time)
        if not events:
            return events

        tickers = self._fetch_ticker_map()
        current_info: dict[str, dict] = {}
        for sym in {ev.venue_symbol for ev in events}:
            info = self._fetch_current_funding(sym)
            if info:
                current_info[sym] = info

        # Per-symbol interval learned from the current funding_rate endpoint.
        interval_by_sym: dict[str, int] = {}
        next_ft_by_sym: dict[str, str] = {}
        for sym, info in current_info.items():
            fi = info.get("fundingInterval")
            try:
                if fi is not None:
                    interval_by_sym[sym] = int(fi)
            except (TypeError, ValueError):
                pass
            nft_ms = _to_float(info.get("nextFundingTime"))
            if nft_ms is not None and nft_ms > 0:
                next_ft_by_sym[sym] = datetime.fromtimestamp(
                    nft_ms / 1000, tz=timezone.utc
                ).isoformat()

        # Identify the latest event per symbol for ticker-style enrichment.
        latest_idx: dict[str, int] = {}
        for i, ev in enumerate(events):
            prev = latest_idx.get(ev.venue_symbol)
            if prev is None or events[prev].ts < ev.ts:
                latest_idx[ev.venue_symbol] = i

        enriched: list[RawFundingEvent] = []
        for i, ev in enumerate(events):
            updates: dict[str, Any] = {}

            interval = interval_by_sym.get(ev.venue_symbol)
            if interval and interval > 0:
                updates["funding_interval_hours"] = interval

            if latest_idx.get(ev.venue_symbol) == i:
                t = tickers.get(ev.venue_symbol)
                if t:
                    vol = _to_float(t.get("quoteVol"))
                    if vol is None:
                        vol = _to_float(t.get("baseVol"))
                    if vol is not None:
                        updates["volume_24h"] = vol
                    ticker_mark = _to_float(t.get("markPrice"))
                    if ev.mark_price is None and ticker_mark is not None:
                        updates["mark_price"] = ticker_mark
                nft_iso = next_ft_by_sym.get(ev.venue_symbol)
                if nft_iso:
                    updates["next_funding_time"] = nft_iso

            enriched.append(ev.model_copy(update=updates) if updates else ev)
        return enriched

    def normalize_symbol(self, raw_symbol: str) -> str:
        return raw_symbol.upper()

    # ---- market-metrics snapshot -------------------------------------------

    def fetch_market_metrics(
        self,
        symbols: list[str],
        limit: int = 100,
    ) -> list[RawFundingEvent]:
        """Build one current-ts RawFundingEvent per symbol from public endpoints.

        Bitunix has no public open-interest, index-price or level-1 book
        endpoints, so the snapshot only fills:
          * mark_price     <- tickers.markPrice   (or current funding_rate row)
          * volume_24h     <- tickers.quoteVol (fallback baseVol)
          * funding_rate   <- funding_rate endpoint (fundingRate)
          * next_funding_time / funding_interval_hours <- funding_rate endpoint

        ``open_interest``, ``index_price`` and ``bid_ask_spread_bps`` stay
        ``None`` -> normalization marks them as placeholders.
        """
        if not symbols:
            return []
        wanted = [s.upper() for s in symbols]
        tickers = self._fetch_ticker_map()
        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawFundingEvent] = []
        for sym in sorted(set(wanted)):
            t = tickers.get(sym) or {}
            info = self._fetch_current_funding(sym) or {}

            mark = _to_float(t.get("markPrice"))
            if mark is None:
                mark = _to_float(info.get("markPrice"))
            vol = _to_float(t.get("quoteVol"))
            if vol is None:
                vol = _to_float(t.get("baseVol"))
            rate = _to_float(info.get("fundingRate"))
            interval = None
            try:
                if info.get("fundingInterval") is not None:
                    interval = int(info["fundingInterval"])
            except (TypeError, ValueError):
                pass
            nft_ms = _to_float(info.get("nextFundingTime"))
            next_ft_iso: str | None = None
            if nft_ms is not None and nft_ms > 0:
                next_ft_iso = datetime.fromtimestamp(
                    nft_ms / 1000, tz=timezone.utc
                ).isoformat()
            if all(x is None for x in (mark, vol)) and rate is None:
                continue
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    funding_rate=rate if rate is not None else 0.0,
                    mark_price=mark,
                    index_price=None,
                    open_interest=None,
                    volume_24h=vol,
                    bid_ask_spread_bps=None,
                    next_funding_time=next_ft_iso,
                    funding_interval_hours=interval or self.default_funding_interval_hours,
                    raw_payload={
                        "source": "market_metrics_snapshot",
                        "ticker": dict(t),
                        "funding_rate": dict(info) if info else {},
                    },
                )
            )
        return out

    # ---- orderbook snapshot -----------------------------------------------

    def _safe_get(self, path: str, params: dict | None = None) -> Any:
        try:
            return self._http_get(path, params)
        except Exception:
            return None

    def fetch_orderbook_snapshot(
        self,
        symbols: list[str],
        levels: int = 10,
    ) -> list[RawOrderbookSnapshot]:
        """Fetch current L2 depth via /api/v1/futures/market/depth.

        Bitunix depth endpoint accepts ``symbol`` and ``limit`` (number
        of levels per side). Response has ``data.bids`` / ``data.asks``
        as [[price, qty], ...] lists.

        The wrapper is ``{"code": 0, "data": {...}, "msg": "Success"}``.
        Any non-zero code (rate limit, unknown symbol, etc.) is stored as
        an error snapshot so failures are visible in the DB, rather than
        silently producing a row with empty bids.
        """
        if not symbols:
            return []
        limit = max(1, min(int(levels), 50))
        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawOrderbookSnapshot] = []
        for sym in (s.upper() for s in symbols):
            raw = self._safe_get(
                "/api/v1/futures/market/depth",
                {"symbol": sym, "limit": limit},
            )
            if not isinstance(raw, dict):
                # Network failure or completely malformed response — skip
                continue

            # Check Bitunix API-level error code (rate limit, bad symbol, etc.)
            api_code = raw.get("code")
            if api_code is not None and int(api_code) != 0:
                out.append(RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    bids=[],
                    asks=[],
                    levels_requested=levels,
                    parse_status="api_error",
                    parse_error=raw.get("msg") or f"code={api_code}",
                    depth_source="none",
                    raw_payload={"code": api_code, "msg": raw.get("msg")},
                ))
                continue

            data = raw.get("data") or {}
            try:
                bids = [[float(p), float(q)] for p, q in data.get("bids", [])[:levels]]
                asks = [[float(p), float(q)] for p, q in data.get("asks", [])[:levels]]
            except (TypeError, ValueError) as exc:
                out.append(RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    bids=[],
                    asks=[],
                    levels_requested=levels,
                    parse_status="parse_error",
                    parse_error=str(exc),
                    depth_source="none",
                    raw_payload={"code": api_code, "data_keys": list(data.keys())},
                ))
                continue

            parse_status = "ok" if (bids or asks) else "empty_response"
            out.append(
                RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    bids=bids,
                    asks=asks,
                    levels_requested=levels,
                    parse_status=parse_status,
                    depth_source="l2_orderbook",
                    raw_payload={"ts": data.get("ts")},
                )
            )
        return out

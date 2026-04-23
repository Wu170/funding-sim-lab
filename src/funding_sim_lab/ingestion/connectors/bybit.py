"""Bybit v5 linear-perpetual connector — reference implementation.

Subclass of :class:`HttpConnectorTemplate`. Uses the public ``/v5`` endpoints
(no authentication required for these paths):

* ``GET /v5/market/instruments-info?category=linear`` — instrument metadata
* ``GET /v5/market/funding/history?category=linear&symbol=...`` — funding history
* ``GET /v5/market/tickers?category=linear`` — ticker snapshot used to
  opportunistically enrich the **latest** funding event per symbol with
  mark / index / next-funding-time / volume / open-interest / spread.

Design notes:

* Bybit linear perpetual ``symbol`` is already the canonical form
  (e.g. ``BTCUSDT``) — no symbol translation needed.
* Funding history only returns rate + timestamp. Ticker fields are
  *current-time* values, so we attach them **only to the latest event**
  per symbol (the one whose ``fundingRateTimestamp`` is closest to ticker
  time). Older events keep ``None`` for those fields so the normalization
  layer correctly marks them as placeholders. This avoids pretending that
  historical rows have accurate mark/volume/OI values.
* Response wrapper: ``{"retCode": 0, "retMsg": "OK", "result": {...}, ...}``.

HTTP I/O goes through ``_http_get``; tests monkeypatch it so the rest of
the pipeline (normalize -> store -> ingestion_runs) can be exercised
without the network.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from funding_sim_lab.ingestion.connectors.template import HttpConnectorTemplate
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent, RawOpenInterestPoint, RawOrderbookSnapshot


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BybitReferenceConnector(HttpConnectorTemplate):
    exchange_name = "bybit"
    base_url = "https://api.bybit.com"
    default_funding_interval_hours = 8

    # ---- HTTP hook ---------------------------------------------------------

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
        return "/v5/market/instruments-info", {"category": "linear", "limit": 1000}

    def _funding_history_endpoint(
        self, symbol: str, limit: int, end_time: datetime | None
    ) -> tuple[str, dict | None]:
        params: dict[str, Any] = {
            "category": "linear",
            "symbol": symbol.upper(),
            "limit": min(max(limit, 1), 200),
        }
        if end_time is not None:
            params["endTime"] = int(end_time.timestamp() * 1000)
        return "/v5/market/funding/history", params

    def _tickers_endpoint(self) -> tuple[str, dict | None]:
        return "/v5/market/tickers", {"category": "linear"}

    # ---- parsers -----------------------------------------------------------

    def _to_instruments(self, raw: Any) -> list[InstrumentInfo]:
        if not isinstance(raw, dict):
            return []
        data = raw.get("result", {}).get("list", []) or []
        out: list[InstrumentInfo] = []
        for s in data:
            if s.get("contractType") != "LinearPerpetual":
                continue
            quote = s.get("quoteCoin") or "USDT"
            if quote not in ("USDT", "USDC"):
                continue
            symbol = s.get("symbol")
            if not symbol:
                continue
            out.append(
                InstrumentInfo(
                    exchange=self.exchange_name,
                    venue_symbol=symbol,
                    canonical_symbol=symbol,  # Bybit linear symbols are already canonical.
                    contract_type="perpetual",
                    base_asset=s.get("baseCoin"),
                    quote_asset=quote,
                    settle_asset=s.get("settleCoin") or quote,
                    funding_interval_hours=self.default_funding_interval_hours,
                    is_active=(s.get("status") == "Trading"),
                )
            )
        return out

    def _to_raw_events(self, raw: Any, symbol: str) -> list[RawFundingEvent]:
        if not isinstance(raw, dict):
            return []
        data = raw.get("result", {}).get("list", []) or []
        out: list[RawFundingEvent] = []
        for r in data:
            try:
                ts_ms = int(r["fundingRateTimestamp"])
                rate = float(r["fundingRate"])
            except (KeyError, TypeError, ValueError):
                continue
            ts_iso = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=symbol.upper(),
                    ts=ts_iso,
                    funding_rate=rate,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload=dict(r),
                )
            )
        return out

    # ---- enrichment: attach ticker fields to the latest event --------------

    def _safe_get(self, path: str, params: dict | None = None) -> Any:
        try:
            return self._http_get(path, params)
        except Exception:
            return None

    def _fetch_ticker_map(self) -> dict[str, dict]:
        """Return ``{symbol -> ticker_row}`` for all linear perpetuals."""
        path, params = self._tickers_endpoint()
        raw = self._safe_get(path, params)
        if not isinstance(raw, dict):
            return {}
        rows = raw.get("result", {}).get("list", []) or []
        return {row.get("symbol"): row for row in rows if row.get("symbol")}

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
        if not tickers:
            return events

        # Find the latest event per symbol (by ISO ts).
        latest_idx: dict[str, int] = {}
        for i, ev in enumerate(events):
            prev = latest_idx.get(ev.venue_symbol)
            if prev is None or events[prev].ts < ev.ts:
                latest_idx[ev.venue_symbol] = i

        enriched: list[RawFundingEvent] = []
        for i, ev in enumerate(events):
            if latest_idx.get(ev.venue_symbol) != i:
                enriched.append(ev)
                continue
            t = tickers.get(ev.venue_symbol)
            if not t:
                enriched.append(ev)
                continue

            mark = _to_float(t.get("markPrice"))
            index = _to_float(t.get("indexPrice"))
            oi = _to_float(t.get("openInterest"))
            vol = _to_float(t.get("turnover24h"))
            if vol is None:
                vol = _to_float(t.get("volume24h"))
            bid = _to_float(t.get("bid1Price"))
            ask = _to_float(t.get("ask1Price"))
            spread_bps: float | None = None
            if bid is not None and ask is not None and bid > 0 and ask >= bid:
                mid = (bid + ask) / 2.0
                if mid > 0:
                    spread_bps = round((ask - bid) / mid * 10_000, 4)

            next_ft_ms = _to_float(t.get("nextFundingTime"))
            next_ft_iso: str | None = None
            if next_ft_ms is not None and next_ft_ms > 0:
                next_ft_iso = datetime.fromtimestamp(
                    next_ft_ms / 1000, tz=timezone.utc
                ).isoformat()

            enriched.append(
                ev.model_copy(
                    update={
                        "mark_price": mark if mark is not None else ev.mark_price,
                        "index_price": index if index is not None else ev.index_price,
                        "open_interest": oi,
                        "volume_24h": vol,
                        "bid_ask_spread_bps": spread_bps,
                        "next_funding_time": next_ft_iso or ev.next_funding_time,
                    }
                )
            )
        return enriched

    def normalize_symbol(self, raw_symbol: str) -> str:
        return raw_symbol.upper()

    # ---- market-metrics snapshot -------------------------------------------

    def fetch_market_metrics(
        self,
        symbols: list[str],
        limit: int = 100,
    ) -> list[RawFundingEvent]:
        """Build one current-ts RawFundingEvent per symbol from /v5/market/tickers.

        A single public call populates mark / index / OI / volume / spread /
        funding_rate / next_funding_time. Any field missing from the ticker
        row stays ``None`` so the normalizer records it as a placeholder.
        """
        if not symbols:
            return []
        tickers = self._fetch_ticker_map()
        if not tickers:
            return []
        now_iso = datetime.now(timezone.utc).isoformat()
        wanted = {s.upper() for s in symbols}
        out: list[RawFundingEvent] = []
        for sym in sorted(wanted):
            t = tickers.get(sym)
            if not t:
                continue
            mark = _to_float(t.get("markPrice"))
            index = _to_float(t.get("indexPrice"))
            oi = _to_float(t.get("openInterest"))
            vol = _to_float(t.get("turnover24h"))
            if vol is None:
                vol = _to_float(t.get("volume24h"))
            rate = _to_float(t.get("fundingRate"))
            bid = _to_float(t.get("bid1Price"))
            ask = _to_float(t.get("ask1Price"))
            spread_bps: float | None = None
            if bid is not None and ask is not None and bid > 0 and ask >= bid:
                mid = (bid + ask) / 2.0
                if mid > 0:
                    spread_bps = round((ask - bid) / mid * 10_000, 4)
            next_ft_ms = _to_float(t.get("nextFundingTime"))
            next_ft_iso: str | None = None
            if next_ft_ms is not None and next_ft_ms > 0:
                next_ft_iso = datetime.fromtimestamp(
                    next_ft_ms / 1000, tz=timezone.utc
                ).isoformat()
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    funding_rate=rate if rate is not None else 0.0,
                    mark_price=mark,
                    index_price=index,
                    open_interest=oi,
                    volume_24h=vol,
                    bid_ask_spread_bps=spread_bps,
                    next_funding_time=next_ft_iso,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload={"source": "market_metrics_snapshot", "ticker": dict(t)},
                )
            )
        return out

    # ---- open-interest history --------------------------------------------

    def fetch_open_interest_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawOpenInterestPoint]:
        """Fetch public OI history via /v5/market/open-interest.

        ``intervalTime`` is fixed to ``1h`` so the tolerance aligner can
        match against 8h funding snapshots within the default 1h window.
        """
        if not symbols:
            return []
        out: list[RawOpenInterestPoint] = []
        for sym in (s.upper() for s in symbols):
            params: dict[str, Any] = {
                "category": "linear",
                "symbol": sym,
                "intervalTime": "1h",
                "limit": max(1, min(int(limit), 200)),
            }
            if end_time is not None:
                params["endTime"] = int(end_time.timestamp() * 1000)
            try:
                raw = self._http_get("/v5/market/open-interest", params)
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            rows = raw.get("result", {}).get("list", []) or []
            for row in rows:
                ts_ms = row.get("timestamp")
                oi = _to_float(row.get("openInterest"))
                if ts_ms is None or oi is None:
                    continue
                try:
                    ts_iso = datetime.fromtimestamp(
                        int(ts_ms) / 1000, tz=timezone.utc
                    ).isoformat()
                except (TypeError, ValueError):
                    continue
                out.append(
                    RawOpenInterestPoint(
                        exchange=self.exchange_name,
                        venue_symbol=sym,
                        ts=ts_iso,
                        open_interest=oi,
                        raw_payload=dict(row),
                    )
                )
        return out

    # ---- orderbook snapshot -----------------------------------------------

    def fetch_orderbook_snapshot(
        self,
        symbols: list[str],
        levels: int = 10,
    ) -> list[RawOrderbookSnapshot]:
        """Fetch current L2 depth via /v5/market/orderbook.

        Bybit supports limit 1–200 for linear perpetuals.
        Response wrapper: ``{"retCode": 0, "retMsg": "OK", "result": {...}}``.
        A non-zero ``retCode`` (e.g. rate limit or bad symbol) results in an
        error snapshot so failures are recorded in the DB.
        """
        if not symbols:
            return []
        limit = max(1, min(int(levels), 200))
        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawOrderbookSnapshot] = []
        for sym in (s.upper() for s in symbols):
            raw = self._safe_get(
                "/v5/market/orderbook",
                {"category": "linear", "symbol": sym, "limit": limit},
            )
            if not isinstance(raw, dict):
                continue

            ret_code = raw.get("retCode")
            if ret_code is not None and int(ret_code) != 0:
                out.append(RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    bids=[],
                    asks=[],
                    levels_requested=levels,
                    parse_status="api_error",
                    parse_error=raw.get("retMsg") or f"retCode={ret_code}",
                    depth_source="none",
                    raw_payload={"retCode": ret_code, "retMsg": raw.get("retMsg")},
                ))
                continue

            result = raw.get("result") or {}
            try:
                bids = [[float(p), float(q)] for p, q in result.get("b", [])[:levels]]
                asks = [[float(p), float(q)] for p, q in result.get("a", [])[:levels]]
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
                    raw_payload={"retCode": ret_code},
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
                    raw_payload={"seq": result.get("seq"), "ts": result.get("ts")},
                )
            )
        return out

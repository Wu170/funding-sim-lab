"""Binance USDT-M perpetual connector — reference implementation.

Subclass of `HttpConnectorTemplate`. Uses the public `/fapi/v1` endpoints
(`exchangeInfo`, `fundingRate`). No auth required for these paths.

HTTP I/O goes through `_http_get`; tests monkeypatch it so the rest of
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


class BinanceReferenceConnector(HttpConnectorTemplate):
    exchange_name = "binance"
    base_url = "https://fapi.binance.com"

    def _http_get(self, path: str, params: dict | None = None) -> Any:
        # Imported lazily so the module stays importable even if `requests`
        # is not installed in minimal environments; tests monkeypatch this.
        import urllib.parse
        import urllib.request
        import json as _json

        url = self.base_url + path
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "funding-sim-lab/0"})
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            return _json.loads(resp.read().decode("utf-8"))

    def _instruments_endpoint(self) -> tuple[str, dict | None]:
        return "/fapi/v1/exchangeInfo", None

    def _funding_history_endpoint(
        self, symbol: str, limit: int, end_time: datetime | None
    ) -> tuple[str, dict | None]:
        params: dict[str, Any] = {"symbol": symbol, "limit": min(limit, 1000)}
        if end_time is not None:
            params["endTime"] = int(end_time.timestamp() * 1000)
        return "/fapi/v1/fundingRate", params

    def _to_instruments(self, raw: Any) -> list[InstrumentInfo]:
        symbols = raw.get("symbols", []) if isinstance(raw, dict) else []
        out: list[InstrumentInfo] = []
        for s in symbols:
            if s.get("contractType") != "PERPETUAL":
                continue
            if s.get("quoteAsset") != "USDT":
                continue
            venue = s.get("symbol")
            base = s.get("baseAsset")
            out.append(
                InstrumentInfo(
                    exchange=self.exchange_name,
                    venue_symbol=venue,
                    canonical_symbol=venue,  # Binance USDT-M symbols are already canonical
                    contract_type="perpetual",
                    base_asset=base,
                    quote_asset="USDT",
                    settle_asset="USDT",
                    funding_interval_hours=self.default_funding_interval_hours,
                    is_active=s.get("status") == "TRADING",
                )
            )
        return out

    def _to_raw_events(self, raw: Any, symbol: str) -> list[RawFundingEvent]:
        if not isinstance(raw, list):
            return []
        out: list[RawFundingEvent] = []
        for r in raw:
            try:
                ts_ms = int(r["fundingTime"])
                rate = float(r["fundingRate"])
            except (KeyError, TypeError, ValueError):
                continue
            ts_iso = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
            mark = r.get("markPrice")
            mark_f = float(mark) if mark is not None else None
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=symbol,
                    ts=ts_iso,
                    funding_rate=rate,
                    mark_price=mark_f,
                    index_price=None,
                    next_funding_time=None,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload=dict(r),
                )
            )
        return out

    def normalize_symbol(self, raw_symbol: str) -> str:
        return raw_symbol.upper()

    # ---- market-metrics snapshot -------------------------------------------

    def _safe_get(self, path: str, params: dict | None = None) -> Any:
        try:
            return self._http_get(path, params)
        except Exception:
            return None

    def fetch_market_metrics(
        self,
        symbols: list[str],
        limit: int = 100,
    ) -> list[RawFundingEvent]:
        """Build one current-ts RawFundingEvent per symbol from public endpoints.

        Combines:
          * /fapi/v1/premiumIndex         -> mark/index/lastFundingRate/nextFundingTime
          * /fapi/v1/openInterest?symbol  -> open_interest (one call per symbol)
          * /fapi/v1/ticker/24hr          -> 24h quote volume
          * /fapi/v1/ticker/bookTicker    -> bid/ask (spread_bps)

        Endpoints that fail are tolerated silently -> the missing field
        stays ``None`` so normalization records it as a placeholder.
        """
        if not symbols:
            return []
        wanted = {s.upper() for s in symbols}

        premium_raw = self._safe_get("/fapi/v1/premiumIndex", None)
        premium: dict[str, dict] = {}
        if isinstance(premium_raw, list):
            for row in premium_raw:
                sym = row.get("symbol")
                if sym in wanted:
                    premium[sym] = row

        vol_raw = self._safe_get("/fapi/v1/ticker/24hr", None)
        vol_map: dict[str, dict] = {}
        if isinstance(vol_raw, list):
            for row in vol_raw:
                sym = row.get("symbol")
                if sym in wanted:
                    vol_map[sym] = row

        book_raw = self._safe_get("/fapi/v1/ticker/bookTicker", None)
        book_map: dict[str, dict] = {}
        if isinstance(book_raw, list):
            for row in book_raw:
                sym = row.get("symbol")
                if sym in wanted:
                    book_map[sym] = row

        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawFundingEvent] = []
        for sym in sorted(wanted):
            p = premium.get(sym) or {}
            v = vol_map.get(sym) or {}
            b = book_map.get(sym) or {}

            mark = _to_float(p.get("markPrice"))
            index = _to_float(p.get("indexPrice"))
            rate = _to_float(p.get("lastFundingRate"))
            next_ft_ms = _to_float(p.get("nextFundingTime"))
            next_ft_iso: str | None = None
            if next_ft_ms is not None and next_ft_ms > 0:
                next_ft_iso = datetime.fromtimestamp(
                    next_ft_ms / 1000, tz=timezone.utc
                ).isoformat()

            vol = _to_float(v.get("quoteVolume"))

            bid = _to_float(b.get("bidPrice"))
            ask = _to_float(b.get("askPrice"))
            spread_bps: float | None = None
            if bid is not None and ask is not None and bid > 0 and ask >= bid:
                mid = (bid + ask) / 2.0
                if mid > 0:
                    spread_bps = round((ask - bid) / mid * 10_000, 4)

            oi_raw = self._safe_get("/fapi/v1/openInterest", {"symbol": sym})
            oi: float | None = None
            if isinstance(oi_raw, dict):
                oi = _to_float(oi_raw.get("openInterest"))

            # Only emit a row if we got at least ONE real field.
            if all(x is None for x in (mark, index, oi, vol, spread_bps)) and rate is None:
                continue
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
                    raw_payload={
                        "source": "market_metrics_snapshot",
                        "premium_index": p,
                        "ticker_24h": v,
                        "book_ticker": b,
                        "open_interest": oi_raw if isinstance(oi_raw, dict) else None,
                    },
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
        """Fetch public OI history via /futures/data/openInterestHist.

        Period is fixed at ``1h`` so the emitted series aligns naturally
        with 8h funding cycles (the alignment layer tolerates <=1h drift
        by default). ``limit`` is clipped to 500 by the exchange.
        """
        if not symbols:
            return []
        out: list[RawOpenInterestPoint] = []
        for sym in (s.upper() for s in symbols):
            params: dict[str, Any] = {
                "symbol": sym,
                "period": "1h",
                "limit": max(1, min(int(limit), 500)),
            }
            if end_time is not None:
                params["endTime"] = int(end_time.timestamp() * 1000)
            raw = self._safe_get("/futures/data/openInterestHist", params)
            if not isinstance(raw, list):
                continue
            for row in raw:
                ts_ms = row.get("timestamp")
                oi = _to_float(row.get("sumOpenInterest"))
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
        """Fetch current L2 depth via /fapi/v1/depth.

        Binance USDT-M supports limit ∈ {5, 10, 20, 50, 100, 500, 1000}.
        We use the smallest bucket that covers ``levels``.
        """
        if not symbols:
            return []
        # Map requested depth to the nearest supported bucket
        _buckets = [5, 10, 20, 50, 100, 500, 1000]
        bucket = next((b for b in _buckets if b >= levels), 1000)
        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawOrderbookSnapshot] = []
        for sym in (s.upper() for s in symbols):
            raw = self._safe_get("/fapi/v1/depth", {"symbol": sym, "limit": bucket})
            if not isinstance(raw, dict):
                continue
            bids = [[float(p), float(q)] for p, q in raw.get("bids", [])[:levels]]
            asks = [[float(p), float(q)] for p, q in raw.get("asks", [])[:levels]]
            out.append(
                RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=sym,
                    ts=now_iso,
                    bids=bids,
                    asks=asks,
                    levels_requested=levels,
                    raw_payload={"lastUpdateId": raw.get("lastUpdateId")},
                )
            )
        return out
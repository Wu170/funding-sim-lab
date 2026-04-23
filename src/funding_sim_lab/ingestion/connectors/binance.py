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
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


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

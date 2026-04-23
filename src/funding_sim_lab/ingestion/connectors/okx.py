"""OKX USDT-margined perpetual connector — reference implementation.

Subclass of :class:`HttpConnectorTemplate`. Uses the public ``/api/v5/public``
endpoints:

* ``GET /api/v5/public/instruments?instType=SWAP`` — instrument metadata
* ``GET /api/v5/public/funding-rate-history?instId=...&limit=...`` — history

No authentication is required for these paths.

Notable differences vs Binance USDT-M:

* OKX perpetual ``instId`` uses dashes and a ``-SWAP`` suffix
  (e.g. ``BTC-USDT-SWAP``) rather than Binance's concatenated ``BTCUSDT``.
  The connector accepts both the canonical ``BTCUSDT`` and the native
  ``BTC-USDT-SWAP`` form as input symbols.
* Funding history payloads do **not** include mark/index price, so those
  fields are reported as placeholders by the normalization layer.
* Responses are wrapped as ``{"code": "0", "msg": "", "data": [...]}``.
* Funding interval is variable per instrument but commonly 8h; we advertise
  ``funding_interval_mode="variable"`` in the capability matrix.

HTTP I/O goes through ``_http_get``; tests monkeypatch it so the rest of
the pipeline (normalize -> store -> ingestion_runs) can be exercised
without the network.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from funding_sim_lab.ingestion.connectors.template import HttpConnectorTemplate
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


def _canonical_from_parts(base: str | None, quote: str | None) -> str | None:
    if not base or not quote:
        return None
    return f"{base}{quote}".upper()


def _venue_from_canonical(canonical: str) -> str:
    """Best-effort translation from canonical (e.g. ``BTCUSDT``) to OKX
    perpetual ``instId`` (``BTC-USDT-SWAP``).

    Assumes USDT or USDC quote. Falls back to treating the trailing 4
    characters as quote. Raises :class:`ValueError` if nothing plausible.
    """
    s = canonical.upper()
    if "-" in s and s.endswith("SWAP"):
        return s  # already a venue instId
    for quote in ("USDT", "USDC", "USD"):
        if s.endswith(quote) and len(s) > len(quote):
            base = s[: -len(quote)]
            return f"{base}-{quote}-SWAP"
    raise ValueError(f"Cannot translate '{canonical}' to an OKX instId")


class OkxReferenceConnector(HttpConnectorTemplate):
    exchange_name = "okx"
    base_url = "https://www.okx.com"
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
        return "/api/v5/public/instruments", {"instType": "SWAP"}

    def _funding_history_endpoint(
        self, symbol: str, limit: int, end_time: datetime | None
    ) -> tuple[str, dict | None]:
        inst_id = self._resolve_venue_symbol(symbol)
        params: dict[str, Any] = {"instId": inst_id, "limit": min(max(limit, 1), 100)}
        if end_time is not None:
            # OKX `before` filters to records with ts <= before.
            params["before"] = str(int(end_time.timestamp() * 1000))
        return "/api/v5/public/funding-rate-history", params

    # ---- parsers -----------------------------------------------------------

    def _to_instruments(self, raw: Any) -> list[InstrumentInfo]:
        data = raw.get("data", []) if isinstance(raw, dict) else []
        out: list[InstrumentInfo] = []
        for s in data:
            if s.get("instType") != "SWAP":
                continue
            # Keep linear USDT/USDC-settled perps; skip inverse (coin-margined).
            if s.get("ctType") and s.get("ctType") != "linear":
                continue
            settle = s.get("settleCcy")
            if settle not in ("USDT", "USDC"):
                continue
            inst_id = s.get("instId")
            if not inst_id:
                continue
            base = s.get("ctValCcy") or s.get("baseCcy") or inst_id.split("-")[0]
            quote = s.get("quoteCcy") or settle
            canonical = _canonical_from_parts(base, quote) or inst_id
            out.append(
                InstrumentInfo(
                    exchange=self.exchange_name,
                    venue_symbol=inst_id,
                    canonical_symbol=canonical,
                    contract_type="perpetual",
                    base_asset=base,
                    quote_asset=quote,
                    settle_asset=settle,
                    funding_interval_hours=self.default_funding_interval_hours,
                    is_active=(s.get("state") == "live"),
                )
            )
        return out

    def _to_raw_events(self, raw: Any, symbol: str) -> list[RawFundingEvent]:
        # Accept both the wrapped OKX response and a plain list.
        if isinstance(raw, dict):
            data = raw.get("data", [])
        elif isinstance(raw, list):
            data = raw
        else:
            return []
        venue_symbol = self._resolve_venue_symbol(symbol)
        out: list[RawFundingEvent] = []
        for r in data:
            try:
                ts_ms = int(r["fundingTime"])
                # Prefer realizedRate (the actual rate applied); fall back to
                # fundingRate (predicted) — some responses only include one.
                rate_s = r.get("realizedRate") or r.get("fundingRate")
                if rate_s in (None, ""):
                    continue
                rate = float(rate_s)
            except (KeyError, TypeError, ValueError):
                continue
            ts_iso = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=venue_symbol,
                    ts=ts_iso,
                    funding_rate=rate,
                    mark_price=None,
                    index_price=None,
                    next_funding_time=None,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload=dict(r),
                )
            )
        return out

    # ---- symbol translation -----------------------------------------------

    def normalize_symbol(self, raw_symbol: str) -> str:
        """Map OKX venue ``BTC-USDT-SWAP`` -> canonical ``BTCUSDT``."""
        s = raw_symbol.upper()
        if s.endswith("-SWAP"):
            parts = s.split("-")
            if len(parts) >= 3:
                return f"{parts[0]}{parts[1]}"
        return s.replace("-", "")

    def _resolve_venue_symbol(self, symbol: str) -> str:
        """Translate a user-supplied symbol to an OKX ``instId``.

        Prefers an exact match in the cached instruments (either as
        ``venue_symbol`` or ``canonical_symbol``); otherwise falls back to
        the structural rule ``BASE-QUOTE-SWAP``.
        """
        s = symbol.upper()
        if self._instruments_cache is not None:
            for inst in self._instruments_cache:
                if inst.venue_symbol.upper() == s or inst.canonical_symbol.upper() == s:
                    return inst.venue_symbol
        return _venue_from_canonical(s)

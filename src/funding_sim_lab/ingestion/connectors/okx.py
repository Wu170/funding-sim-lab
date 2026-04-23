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
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent, RawOpenInterestPoint, RawOrderbookSnapshot


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_data_row(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    data = raw.get("data")
    if isinstance(data, list) and data:
        row = data[0]
        return row if isinstance(row, dict) else None
    if isinstance(data, dict):
        return data
    return None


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
          * /api/v5/public/mark-price      -> mark_price, index_price
          * /api/v5/public/funding-rate    -> fundingRate, nextFundingTime
          * /api/v5/public/open-interest   -> open_interest (oi in coin units)
          * /api/v5/market/ticker          -> volCcy24h, bidPx/askPx
        """
        if not symbols:
            return []
        # Make sure instrument cache is populated so _resolve_venue_symbol
        # can translate canonical names to instId.
        try:
            self.fetch_instruments()
        except Exception:
            pass
        venue_map: dict[str, str] = {}
        for s in symbols:
            try:
                venue_map[s.upper()] = self._resolve_venue_symbol(s)
            except ValueError:
                continue
        if not venue_map:
            return []

        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawFundingEvent] = []
        for canonical, inst_id in sorted(venue_map.items()):
            mp = self._safe_get(
                "/api/v5/public/mark-price", {"instType": "SWAP", "instId": inst_id}
            )
            fr = self._safe_get("/api/v5/public/funding-rate", {"instId": inst_id})
            oi = self._safe_get(
                "/api/v5/public/open-interest", {"instType": "SWAP", "instId": inst_id}
            )
            tk = self._safe_get("/api/v5/market/ticker", {"instId": inst_id})

            mp_row = _first_data_row(mp)
            fr_row = _first_data_row(fr)
            oi_row = _first_data_row(oi)
            tk_row = _first_data_row(tk)

            mark = _to_float((mp_row or {}).get("markPx"))
            # OKX does not return indexPrice on mark-price endpoint; ticker has it.
            index = _to_float((mp_row or {}).get("idxPx"))
            rate = _to_float((fr_row or {}).get("fundingRate"))
            next_ft_ms = _to_float((fr_row or {}).get("nextFundingTime"))
            next_ft_iso: str | None = None
            if next_ft_ms is not None and next_ft_ms > 0:
                next_ft_iso = datetime.fromtimestamp(
                    next_ft_ms / 1000, tz=timezone.utc
                ).isoformat()
            # OKX `oi` is in contracts; `oiCcy` is in base-coin units; prefer oiCcy.
            oi_val = _to_float((oi_row or {}).get("oiCcy"))
            if oi_val is None:
                oi_val = _to_float((oi_row or {}).get("oi"))
            vol = _to_float((tk_row or {}).get("volCcy24h"))
            bid = _to_float((tk_row or {}).get("bidPx"))
            ask = _to_float((tk_row or {}).get("askPx"))
            spread_bps: float | None = None
            if bid is not None and ask is not None and bid > 0 and ask >= bid:
                mid = (bid + ask) / 2.0
                if mid > 0:
                    spread_bps = round((ask - bid) / mid * 10_000, 4)

            if all(x is None for x in (mark, index, oi_val, vol, spread_bps)) and rate is None:
                continue
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=inst_id,
                    ts=now_iso,
                    funding_rate=rate if rate is not None else 0.0,
                    mark_price=mark,
                    index_price=index,
                    open_interest=oi_val,
                    volume_24h=vol,
                    bid_ask_spread_bps=spread_bps,
                    next_funding_time=next_ft_iso,
                    funding_interval_hours=self.default_funding_interval_hours,
                    raw_payload={
                        "source": "market_metrics_snapshot",
                        "mark_price": mp_row,
                        "funding_rate": fr_row,
                        "open_interest": oi_row,
                        "ticker": tk_row,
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
        """Fetch public OI history via the rubik-stat endpoint.

        OKX exposes OI history per **currency** (ccy), not per instId. The
        series returned at 1H granularity tracks the total SWAP open
        interest for that coin, so for canonical ``BTCUSDT`` and
        ``BTCUSDC`` we return the same series (reasonable proxy; values
        are bucketed by ccy at the venue level).

        Rows arrive newest-first as ``[ts, oi, vol]``; we translate into
        :class:`RawOpenInterestPoint` rows tagged with the full ``instId``
        as ``venue_symbol`` so snapshot alignment works per-contract.
        """
        if not symbols:
            return []
        try:
            self.fetch_instruments()
        except Exception:
            pass
        out: list[RawOpenInterestPoint] = []
        seen: set[tuple[str, str]] = set()
        for s in symbols:
            try:
                inst_id = self._resolve_venue_symbol(s)
            except ValueError:
                continue
            # BTC-USDT-SWAP -> BTC
            parts = inst_id.split("-")
            ccy = parts[0] if parts else None
            if not ccy:
                continue
            params: dict[str, Any] = {"ccy": ccy, "period": "1H"}
            if end_time is not None:
                params["end"] = str(int(end_time.timestamp() * 1000))
            try:
                raw = self._http_get(
                    "/api/v5/rubik/stat/contracts/open-interest-volume", params
                )
            except Exception:
                continue
            data = raw.get("data") if isinstance(raw, dict) else None
            if not isinstance(data, list):
                continue
            # Keep newest `limit` rows; data is usually newest-first.
            taken = 0
            for row in data:
                if taken >= int(limit):
                    break
                try:
                    ts_ms = int(row[0])
                    oi_val = float(row[1])
                except (IndexError, TypeError, ValueError):
                    continue
                try:
                    ts_iso = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
                except (TypeError, ValueError):
                    continue
                key = (inst_id, ts_iso)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    RawOpenInterestPoint(
                        exchange=self.exchange_name,
                        venue_symbol=inst_id,
                        ts=ts_iso,
                        open_interest=oi_val,
                        raw_payload={"ccy": ccy, "row": list(row)},
                    )
                )
                taken += 1
        return out

    # ---- orderbook snapshot -----------------------------------------------

    def fetch_orderbook_snapshot(
        self,
        symbols: list[str],
        levels: int = 10,
    ) -> list[RawOrderbookSnapshot]:
        """Fetch current L2 depth via /api/v5/market/books.

        OKX supports sz (number of levels) 1–400. The returned ``instId``
        uses OKX's native dash notation (e.g. BTC-USDT-SWAP).
        """
        if not symbols:
            return []
        sz = max(1, min(int(levels), 400))
        now_iso = datetime.now(timezone.utc).isoformat()
        out: list[RawOrderbookSnapshot] = []
        for sym in symbols:
            inst_id = self._resolve_venue_symbol(sym.upper())
            raw = self._safe_get("/api/v5/market/books", {"instId": inst_id, "sz": sz})
            if not isinstance(raw, dict):
                continue
            data_list = raw.get("data", [])
            if not data_list:
                continue
            book = data_list[0]
            bids = [[float(p), float(q)] for p, q, *_ in book.get("bids", [])[:levels]]
            asks = [[float(p), float(q)] for p, q, *_ in book.get("asks", [])[:levels]]
            out.append(
                RawOrderbookSnapshot(
                    exchange=self.exchange_name,
                    venue_symbol=inst_id,
                    ts=now_iso,
                    bids=bids,
                    asks=asks,
                    levels_requested=levels,
                    raw_payload={"ts": book.get("ts")},
                )
            )
        return out

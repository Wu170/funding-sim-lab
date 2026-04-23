"""Scaffold base class for real-exchange connectors.

Subclasses override a small set of hook methods:

* ``_http_get(path, params)`` — perform HTTP request and return parsed JSON.
* ``_to_instruments(raw)``    — convert exchange-info JSON to ``InstrumentInfo``.
* ``_to_raw_events(raw, ...)`` — convert funding-history JSON to ``RawFundingEvent``.

Everything else (symbol normalization, instrument caching, capability
lookup, error propagation) is shared. Tests monkeypatch ``_http_get`` so
no real network I/O is required.
"""
from __future__ import annotations

from abc import abstractmethod
from datetime import datetime
from typing import Any

from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


class HttpConnectorTemplate(ExchangeConnector):
    """Template for real-exchange connectors speaking HTTP.

    Override `base_url`, `exchange_name`, and the three underscore hooks.
    Do **not** override `fetch_instruments` / `fetch_funding_history`
    unless a venue-specific path truly needs different orchestration —
    the template already handles caching, symbol normalization and errors.
    """

    exchange_name: str = ""
    base_url: str = ""
    is_stub: bool = False

    #: Exchange-specific funding interval hours (USDT-M Binance = 8h).
    default_funding_interval_hours: int = 8

    def __init__(self) -> None:
        self._instruments_cache: list[InstrumentInfo] | None = None

    # ---- hooks subclasses must implement -----------------------------------

    @abstractmethod
    def _http_get(self, path: str, params: dict | None = None) -> Any:
        """Return parsed JSON from `{base_url}{path}`."""

    @abstractmethod
    def _instruments_endpoint(self) -> tuple[str, dict | None]:
        """Return `(path, params)` for exchange instruments/info."""

    @abstractmethod
    def _funding_history_endpoint(
        self, symbol: str, limit: int, end_time: datetime | None
    ) -> tuple[str, dict | None]:
        """Return `(path, params)` for funding-history of a single symbol."""

    @abstractmethod
    def _to_instruments(self, raw: Any) -> list[InstrumentInfo]:
        """Parse exchange-info JSON into canonical `InstrumentInfo` list."""

    @abstractmethod
    def _to_raw_events(self, raw: Any, symbol: str) -> list[RawFundingEvent]:
        """Parse one symbol's funding history JSON."""

    # ---- shared implementation ---------------------------------------------

    def list_supported_symbols(self) -> list[str]:
        return [i.canonical_symbol for i in self.fetch_instruments()]

    def fetch_instruments(self) -> list[InstrumentInfo]:
        if self._instruments_cache is not None:
            return self._instruments_cache
        path, params = self._instruments_endpoint()
        raw = self._http_get(path, params)
        self._instruments_cache = self._to_instruments(raw)
        return self._instruments_cache

    def fetch_funding_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        out: list[RawFundingEvent] = []
        for sym in symbols:
            path, params = self._funding_history_endpoint(sym, limit, end_time)
            raw = self._http_get(path, params)
            out.extend(self._to_raw_events(raw, sym))
        return out

    # ---- capability convenience -------------------------------------------

    @property
    def capability(self):
        return get_capability(self.exchange_name)

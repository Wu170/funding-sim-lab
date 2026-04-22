"""Symbol normalization across exchanges.

Maps venue-specific tickers to a canonical symbol that upstream code uses.
Default strategy: rely on the connector's own `normalize_symbol`, but allow
overriding via an explicit mapping table.
"""
from __future__ import annotations

from funding_sim_lab.ingestion.base import ExchangeConnector


def to_canonical(connector: ExchangeConnector, venue_symbol: str) -> str:
    try:
        return connector.normalize_symbol(venue_symbol)
    except Exception:
        return venue_symbol.upper()

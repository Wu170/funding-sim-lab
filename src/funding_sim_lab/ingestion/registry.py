"""Connector registry.

The registry decouples CLI / pipelines from concrete exchange classes. New
connectors can register themselves via `register_connector()` — stubs are
welcome so the framework can show which venues are known but not yet
implemented.
"""
from __future__ import annotations

from typing import Callable

from funding_sim_lab.ingestion.base import ExchangeConnector


_REGISTRY: dict[str, Callable[[], ExchangeConnector]] = {}


def register_connector(name: str, factory: Callable[[], ExchangeConnector]) -> None:
    _REGISTRY[name.lower()] = factory


def get_connector(name: str) -> ExchangeConnector:
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown exchange '{name}'. Registered: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()


def list_connectors() -> list[dict]:
    from funding_sim_lab.ingestion.capabilities import get_capability

    rows: list[dict] = []
    for name in sorted(_REGISTRY.keys()):
        cap = get_capability(name)
        row: dict = {"exchange": name}
        if cap is not None:
            row.update(
                {
                    "status": cap.status,
                    "is_stub": cap.status == "stub",
                    "supports_funding_history": cap.supports_funding_history,
                    "requires_auth": cap.requires_auth,
                }
            )
        else:
            row["status"] = "unknown"
        rows.append(row)
    return rows


def _bootstrap() -> None:
    """Register built-in connectors. Kept in one place for discoverability."""
    from funding_sim_lab.ingestion.connectors.mock import MockConnector
    from funding_sim_lab.ingestion.connectors.demo import DemoConnector
    from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
    from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector
    from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
    from funding_sim_lab.ingestion.connectors.bitunix import BitunixReferenceConnector
    from funding_sim_lab.ingestion.connectors import stubs

    register_connector("mock", MockConnector)
    register_connector("demo", DemoConnector)
    register_connector("binance", BinanceReferenceConnector)
    register_connector("okx", OkxReferenceConnector)
    register_connector("bybit", BybitReferenceConnector)
    register_connector("bitunix", BitunixReferenceConnector)
    register_connector("bitget", stubs.BitgetConnector)
    register_connector("gate", stubs.GateConnector)
    register_connector("hyperliquid", stubs.HyperliquidConnector)


_bootstrap()

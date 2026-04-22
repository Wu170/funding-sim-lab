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
    rows: list[dict] = []
    for name in sorted(_REGISTRY.keys()):
        try:
            inst = _REGISTRY[name]()
            rows.append(
                {
                    "exchange": name,
                    "is_stub": bool(getattr(inst, "is_stub", False)),
                    "supported_symbols": inst.list_supported_symbols(),
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            rows.append({"exchange": name, "error": str(exc)})
    return rows


def _bootstrap() -> None:
    """Register built-in connectors. Kept in one place for discoverability."""
    from funding_sim_lab.ingestion.connectors.mock import MockConnector
    from funding_sim_lab.ingestion.connectors.demo import DemoConnector
    from funding_sim_lab.ingestion.connectors import stubs

    register_connector("mock", MockConnector)
    register_connector("demo", DemoConnector)
    register_connector("binance", stubs.BinanceConnector)
    register_connector("okx", stubs.OkxConnector)
    register_connector("bybit", stubs.BybitConnector)
    register_connector("bitget", stubs.BitgetConnector)
    register_connector("gate", stubs.GateConnector)
    register_connector("hyperliquid", stubs.HyperliquidConnector)


_bootstrap()

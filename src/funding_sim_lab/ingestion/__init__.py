"""Multi-exchange ingestion framework.

Public surface intentionally small:

* `ExchangeConnector` — protocol every venue integration implements.
* `registry` — register / look up connectors by name.
* `service` — generic `backfill_funding` pipeline and mock seeder.

Top-level imports are deliberately kept lightweight to avoid an import
cycle between :mod:`funding_sim_lab.ingestion.service` and
:mod:`funding_sim_lab.storage.repository` (the latter imports
:mod:`funding_sim_lab.ingestion.types`, which used to re-trigger the
service import via this package's ``__init__``).  Heavy symbols are
exposed via :pep:`562` ``__getattr__`` and resolved lazily on first
attribute access.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from funding_sim_lab.ingestion.types import (
    InstrumentInfo,
    RawFundingEvent,
    RawOpenInterestPoint,
    RawOrderbookSnapshot,
)

__all__ = [
    "ExchangeConnector",
    "InstrumentInfo",
    "RawFundingEvent",
    "RawOpenInterestPoint",
    "RawOrderbookSnapshot",
    "backfill_funding",
    "backfill_market_metrics",
    "backfill_open_interest",
    "get_connector",
    "list_connectors",
    "register_connector",
    "seed_mock_market_data",
    "snapshot_orderbook_depth",
]

# Map lazy attribute name -> (submodule, attribute in submodule).
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ExchangeConnector": ("funding_sim_lab.ingestion.base", "ExchangeConnector"),
    "get_connector": ("funding_sim_lab.ingestion.registry", "get_connector"),
    "list_connectors": ("funding_sim_lab.ingestion.registry", "list_connectors"),
    "register_connector": ("funding_sim_lab.ingestion.registry", "register_connector"),
    "backfill_funding": ("funding_sim_lab.ingestion.service", "backfill_funding"),
    "backfill_market_metrics": (
        "funding_sim_lab.ingestion.service",
        "backfill_market_metrics",
    ),
    "backfill_open_interest": (
        "funding_sim_lab.ingestion.service",
        "backfill_open_interest",
    ),
    "seed_mock_market_data": (
        "funding_sim_lab.ingestion.service",
        "seed_mock_market_data",
    ),
    "snapshot_orderbook_depth": (
        "funding_sim_lab.ingestion.service",
        "snapshot_orderbook_depth",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(
            f"module 'funding_sim_lab.ingestion' has no attribute {name!r}"
        )
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_ATTRS))


if TYPE_CHECKING:  # pragma: no cover - for type checkers only
    from funding_sim_lab.ingestion.base import ExchangeConnector
    from funding_sim_lab.ingestion.registry import (
        get_connector,
        list_connectors,
        register_connector,
    )
    from funding_sim_lab.ingestion.service import (
        backfill_funding,
        backfill_market_metrics,
        backfill_open_interest,
        seed_mock_market_data,
        snapshot_orderbook_depth,
    )

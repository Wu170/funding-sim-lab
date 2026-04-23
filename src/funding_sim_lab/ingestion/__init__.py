"""Multi-exchange ingestion framework.

Public surface intentionally small:

* `ExchangeConnector` — protocol every venue integration implements.
* `registry` — register / look up connectors by name.
* `service` — generic `backfill_funding` pipeline and mock seeder.
"""
from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.registry import (
    get_connector,
    list_connectors,
    register_connector,
)
from funding_sim_lab.ingestion.service import (
    backfill_funding,
    backfill_market_metrics,
    seed_mock_market_data,
)
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent

__all__ = [
    "ExchangeConnector",
    "InstrumentInfo",
    "RawFundingEvent",
    "backfill_funding",
    "backfill_market_metrics",
    "get_connector",
    "list_connectors",
    "register_connector",
    "seed_mock_market_data",
]

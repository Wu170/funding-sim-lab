"""Universe management package.

Public API::

    from funding_sim_lab.universe import sync_universe, build_universe_summary

``sync_universe`` fetches live instrument lists from every registered
real-exchange connector, normalises them into canonical symbols, and
persists the results in the ``symbol_universe`` table.

``build_universe_summary`` reads the DB and returns a dict suitable for
the ``show-universe`` CLI command.
"""
from __future__ import annotations

from funding_sim_lab.universe.service import (
    build_universe_summary,
    coverage_report,
    get_preset_symbols,
    sync_universe,
    UNIVERSE_PRESETS,
)

__all__ = [
    "sync_universe",
    "build_universe_summary",
    "coverage_report",
    "get_preset_symbols",
    "UNIVERSE_PRESETS",
]

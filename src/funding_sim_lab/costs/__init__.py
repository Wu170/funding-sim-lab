"""Cost model package.

Public entry points:

* :func:`get_profile` — resolve a profile by name.
* :func:`list_profiles` — list all registered profile names.
* :func:`compute_trade_cost` — compute the round-trip cost for a pair trade
  under a given profile.
* :data:`COST_MODEL_VERSION` — version string stored alongside labels for
  reproducibility.
"""
from funding_sim_lab.costs.model import (
    COST_MODEL_VERSION,
    TradeCost,
    compute_trade_cost,
)
from funding_sim_lab.costs.profiles import (
    DEFAULT_PROFILE_NAME,
    CostProfile,
    describe_profile,
    get_profile,
    list_profiles,
)
from funding_sim_lab.costs.rescoring import (
    compare_cost_profiles,
    rescore_row_under_profile,
    summarise_profile_over_rows,
)

__all__ = [
    "COST_MODEL_VERSION",
    "CostProfile",
    "DEFAULT_PROFILE_NAME",
    "TradeCost",
    "compare_cost_profiles",
    "compute_trade_cost",
    "describe_profile",
    "get_profile",
    "list_profiles",
    "rescore_row_under_profile",
    "summarise_profile_over_rows",
]

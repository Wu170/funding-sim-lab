"""Cost profile definitions.

A :class:`CostProfile` captures *all* per-side execution-cost assumptions
for a delta-neutral funding trade. It is intentionally transparent: every
number here can be inspected via ``show-cost-profile`` on the CLI.

Four profiles ship by default:

* ``naive_fixed`` — the legacy assumption (4 bps taker per side, snapshot
  spread captured via ``spread_cost_bps_est``, no size dependence). Kept
  as the backwards-compatible default.
* ``vip0_taker`` — realistic retail VIP0 taker fees per venue, snapshot
  spread, mild size-aware slippage.
* ``mixed_maker_taker`` — 50/50 maker/taker blend (common for patient
  delta-neutral execution where one leg is a limit order).
* ``maker_bias`` — 80% maker, assumes aggressive limit-based entry. Fill
  risk is not modelled; the profile is offered as an optimistic upper
  bound.

Real maker/taker fee tables for USDT-M perpetuals (VIP0 retail, April
2026 ballpark):

==========  ==========  ==========
exchange    maker (bps)  taker (bps)
==========  ==========  ==========
binance     2.0          5.0
bybit       2.0          5.5
okx         2.0          5.0
bitunix     2.0          6.0
==========  ==========  ==========

These are deliberate ballparks, not live-scraped — the point of the
profile system is to make the assumption explicit and switchable.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CostProfile:
    """A single, immutable cost-model configuration.

    Fees are expressed in basis points of notional, per side, per action
    (one entry or one exit). Round-trip cost is therefore
    ``(fee_long + fee_short) * 2`` in bps for the fee component.

    ``base_slippage_bps`` is the one-way slippage assumed at a notional of
    ``slippage_notional_ref`` against a reference 24h-volume pool.
    ``slippage_alpha`` scales slippage by square-root impact:

        size_factor = 1 + alpha * sqrt(notional / min(volume_24h) * 1e4)

    When ``alpha == 0`` (the naive profile) slippage is identically zero.
    """

    name: str
    description: str
    taker_fee_bps: dict[str, float]
    maker_fee_bps: dict[str, float]
    default_taker_fee_bps: float
    default_maker_fee_bps: float
    maker_fraction: float  # 0.0 = all taker, 1.0 = all maker
    base_slippage_bps: float
    slippage_notional_ref: float
    slippage_alpha: float
    notes: str = ""


# --- fee tables (USDT-M perpetuals, VIP0 retail, bps) ----------------
_VIP0_TAKER_BPS: dict[str, float] = {
    "binance": 5.0,
    "bybit": 5.5,
    "okx": 5.0,
    "bitunix": 6.0,
}
_VIP0_MAKER_BPS: dict[str, float] = {
    "binance": 2.0,
    "bybit": 2.0,
    "okx": 2.0,
    "bitunix": 2.0,
}


_PROFILES: dict[str, CostProfile] = {
    "naive_fixed": CostProfile(
        name="naive_fixed",
        description=(
            "Legacy fixed-cost baseline: 2 bps per side per action on every "
            "venue (8 bps round-trip total), snapshot spread, no size-aware "
            "slippage. Byte-compatible with the pre-v1 cost model so "
            "existing labels and tests continue to match."
        ),
        taker_fee_bps={},
        maker_fee_bps={},
        default_taker_fee_bps=2.0,
        default_maker_fee_bps=2.0,
        maker_fraction=0.0,
        base_slippage_bps=0.0,
        slippage_notional_ref=10_000.0,
        slippage_alpha=0.0,
        notes=(
            "Reproduces training.features._spread_cost_bps' "
            "`spread + 2*FEE_BPS_ONE_WAY` assumption: 2 sides x 2 actions x "
            "2 bps = 8 bps round-trip."
        ),
    ),
    "vip0_taker": CostProfile(
        name="vip0_taker",
        description=(
            "VIP0 retail taker-only trading: per-venue taker fees (bin 5, "
            "bybit 5.5, okx 5, bitunix 6 bps), snapshot spread, mild "
            "square-root size slippage (alpha=0.3 on a 100k reference)."
        ),
        taker_fee_bps=dict(_VIP0_TAKER_BPS),
        maker_fee_bps=dict(_VIP0_MAKER_BPS),
        default_taker_fee_bps=5.0,
        default_maker_fee_bps=2.0,
        maker_fraction=0.0,
        base_slippage_bps=0.5,
        slippage_notional_ref=100_000.0,
        slippage_alpha=0.3,
        notes="Conservative realistic retail floor.",
    ),
    "mixed_maker_taker": CostProfile(
        name="mixed_maker_taker",
        description=(
            "50/50 maker-taker blend per side — typical patient delta-neutral "
            "execution where one leg is limit and the other market. Per-venue "
            "fees same as vip0_taker; slippage halved."
        ),
        taker_fee_bps=dict(_VIP0_TAKER_BPS),
        maker_fee_bps=dict(_VIP0_MAKER_BPS),
        default_taker_fee_bps=5.0,
        default_maker_fee_bps=2.0,
        maker_fraction=0.5,
        base_slippage_bps=0.25,
        slippage_notional_ref=100_000.0,
        slippage_alpha=0.3,
        notes="Reasonable default for operators who can wait for fills.",
    ),
    "maker_bias": CostProfile(
        name="maker_bias",
        description=(
            "80% maker / 20% taker. Optimistic: assumes you can hit post-only "
            "limits on most of the entry/exit. Fill-risk and queue-adverse-"
            "selection costs are NOT modelled here."
        ),
        taker_fee_bps=dict(_VIP0_TAKER_BPS),
        maker_fee_bps=dict(_VIP0_MAKER_BPS),
        default_taker_fee_bps=5.0,
        default_maker_fee_bps=2.0,
        maker_fraction=0.8,
        base_slippage_bps=0.1,
        slippage_notional_ref=100_000.0,
        slippage_alpha=0.2,
        notes=(
            "Upper bound on attainable edge; do not use as the production "
            "assumption without modelling fill failure."
        ),
    ),
}


DEFAULT_PROFILE_NAME: str = "naive_fixed"


def list_profiles() -> list[str]:
    return sorted(_PROFILES.keys())


def get_profile(name: str) -> CostProfile:
    try:
        return _PROFILES[name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown cost profile {name!r}. Known: {list_profiles()}"
        ) from exc


def describe_profile(name: str) -> dict:
    """Return a JSON-serialisable description suitable for CLI output."""
    p = get_profile(name)
    return {
        "name": p.name,
        "description": p.description,
        "notes": p.notes,
        "default_taker_fee_bps": p.default_taker_fee_bps,
        "default_maker_fee_bps": p.default_maker_fee_bps,
        "taker_fee_bps": dict(p.taker_fee_bps),
        "maker_fee_bps": dict(p.maker_fee_bps),
        "maker_fraction": p.maker_fraction,
        "base_slippage_bps": p.base_slippage_bps,
        "slippage_notional_ref": p.slippage_notional_ref,
        "slippage_alpha": p.slippage_alpha,
    }

"""Demo rollout: builds observations from multi-exchange canonical snapshots."""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import combinations

from funding_sim_lab.agent.llm_policy import DemoPolicyAgent
from funding_sim_lab.settings import load_settings
from funding_sim_lab.simulator.environment import FundingSimulationEnvironment
from funding_sim_lab.storage.repository import fetch_recent_snapshots


_FALLBACK_OBSERVATIONS: list[dict] = [
    {
        "symbol": "BTCUSDT",
        "long_venue": "mock",
        "short_venue": "demo",
        "funding_edge": 0.0009,
        "cost_bps": 3.2,
        "expected_net_pnl_2_cycles": 14.5,
        "loss_probability": 0.16,
        "recommended_holding_cycles": 2,
    },
    {
        "symbol": "ETHUSDT",
        "long_venue": "demo",
        "short_venue": "mock",
        "funding_edge": 0.0004,
        "cost_bps": 2.8,
        "expected_net_pnl_2_cycles": 6.1,
        "loss_probability": 0.23,
        "recommended_holding_cycles": 1,
    },
]


def _build_observations_from_db(db_url: str, limit_rows: int = 2000) -> list[dict]:
    """Aggregate recent snapshots by canonical symbol and enumerate all
    cross-exchange pairs at the latest shared timestamp per symbol."""
    rows = fetch_recent_snapshots(db_url, limit_rows=limit_rows)
    if not rows:
        return []

    grouped: dict[tuple[str, str], dict[str, dict]] = {}
    for r in rows:
        key = (r["ts"], r["canonical_symbol"])
        grouped.setdefault(key, {})[r["exchange"]] = r

    latest: dict[str, tuple[str, dict[str, dict]]] = {}
    for (ts, sym), by_exch in grouped.items():
        if len(by_exch) < 2:
            continue
        prev = latest.get(sym)
        if prev is None or ts > prev[0]:
            latest[sym] = (ts, by_exch)

    observations: list[dict] = []
    for sym, (_ts, by_exch) in latest.items():
        exchanges = sorted(by_exch.keys())
        for exch_a, exch_b in combinations(exchanges, 2):
            a = by_exch[exch_a]
            b = by_exch[exch_b]
            if a["funding_rate"] <= b["funding_rate"]:
                long_row, short_row = a, b
            else:
                long_row, short_row = b, a
            funding_edge = short_row["funding_rate"] - long_row["funding_rate"]

            avg_spread = (a["bid_ask_spread_bps"] + b["bid_ask_spread_bps"]) / 2.0
            cost_bps = round(avg_spread + 2.0, 4)
            funding_edge_bps = funding_edge * 10000.0
            net_edge_bps_per_cycle = funding_edge_bps - cost_bps
            notional = 10000.0
            expected_net_pnl_2_cycles = round(
                net_edge_bps_per_cycle / 10000.0 * notional * 2, 4
            )
            loss_probability = 0.2 if net_edge_bps_per_cycle > 0 else 0.45
            recommended_holding_cycles = 2 if net_edge_bps_per_cycle > 0 else 1

            observations.append(
                {
                    "symbol": sym,
                    "long_venue": long_row["exchange"],
                    "short_venue": short_row["exchange"],
                    "funding_edge": round(funding_edge, 8),
                    "cost_bps": cost_bps,
                    "expected_net_pnl_2_cycles": expected_net_pnl_2_cycles,
                    "loss_probability": loss_probability,
                    "recommended_holding_cycles": recommended_holding_cycles,
                    "_open_price_long": long_row["mark_price"],
                    "_open_price_short": short_row["mark_price"],
                    "_long_funding": long_row["funding_rate"],
                    "_short_funding": short_row["funding_rate"],
                }
            )
    return observations


def run_demo_rollout(db_url: str | None = None) -> dict:
    if db_url is None:
        db_url = load_settings().app.db_url

    observations = _build_observations_from_db(db_url)
    data_source = "market_snapshots"
    if not observations:
        observations = list(_FALLBACK_OBSERVATIONS)
        data_source = "hardcoded_fallback"

    agent = DemoPolicyAgent()
    env = FundingSimulationEnvironment()

    ranked = agent.rank_candidates(observations)
    best = ranked[0]

    selected = next(
        (
            o
            for o in observations
            if o["symbol"] == best.symbol
            and o["long_venue"] == best.long_venue
            and o["short_venue"] == best.short_venue
        ),
        observations[0],
    )
    open_price_long = float(selected.get("_open_price_long", 100.0))
    open_price_short = float(selected.get("_open_price_short", 100.4))
    long_funding = float(selected.get("_long_funding", 0.0001))
    short_funding = float(selected.get("_short_funding", 0.0008))

    trade = env.open_trade(
        symbol=best.symbol,
        long_venue=best.long_venue,
        short_venue=best.short_venue,
        open_price_long=open_price_long,
        open_price_short=open_price_short,
        holding_cycles=best.recommended_holding_cycles,
    )
    env.settle_cycle(
        trade,
        long_funding=long_funding,
        short_funding=short_funding,
        notional=10000.0,
    )

    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "candidate_count": len(observations),
        "selected_symbol": best.symbol,
        "selected_pair": f"{best.long_venue} / {best.short_venue}",
        "expected_net_pnl_2_cycles": best.expected_net_pnl_2_cycles,
        "simulated_net_pnl_after_1_cycle": trade.net_pnl(),
        "events": trade.events,
    }
